"""Tune-integrated training script for parallel experiments."""


import copy
from itertools import cycle
import json
import os
import pprint
import time

import numpy as np
from ray.tune import logger as tune_logger
import torch
from torch.utils.data import DataLoader, IterableDataset
import wandb

import common
import datasets
import factorized_sampler
import fair_sampler
import join_utils
from neurocard import DataParallelPassthrough, NeuroCard, TotalGradNorm, run_epoch
import train_utils
import transformer
import utils


def RunNegativeGradEpoch(split,
                         model,
                         opt,
                         remain_data,
                         val_data=None,
                         deleted_data=None,
                         batch_size=100,
                         del_batch_size=100,
                         upto=None,
                         epoch_num=None,
                         epochs=1,
                         verbose=False,
                         log_every=10,
                         return_losses=False,
                         table_bits=None,
                         warmups=1000,
                         loader=None,
                         constant_lr=None,
                         use_meters=True,
                         summary_writer=None,
                         lr_scheduler=None,
                         custom_lr_lambda=None,
                         label_smoothing=0.0,
                         alpha=0.5):
    torch.set_grad_enabled(split == 'train')
    model.train() if split == 'train' else model.eval()
    dataset = remain_data
    losses = []

    loader = DataLoader(dataset, batch_size=batch_size)
    deleted_loader = DataLoader(deleted_data, batch_size=del_batch_size)

    # How many orderings to run for the same batch?
    nsamples = 1
    if hasattr(model, 'orderings'):
        nsamples = len(model.orderings)
        if verbose:
            print('setting nsamples to', nsamples)

    dur_meter = train_utils.AverageMeter(
        'dur', lambda v: '{:.0f}s'.format(v), display_average=False)
    lr_meter = train_utils.AverageMeter('lr', ':.5f', display_average=False)
    tups_meter = train_utils.AverageMeter('tups',
                                          utils.HumanFormat,
                                          display_average=False)
    loss_meter = train_utils.AverageMeter('loss (bits/tup)', ':.2f')
    train_throughput = train_utils.AverageMeter('tups/s',
                                                utils.HumanFormat,
                                                display_average=False)
    batch_time = train_utils.AverageMeter('sgd_ms', ':3.1f')
    data_time = train_utils.AverageMeter('data_ms', ':3.1f')
    progress = train_utils.ProgressMeter(upto, [
        batch_time,
        data_time,
        dur_meter,
        lr_meter,
        tups_meter,
        train_throughput,
        loss_meter,
    ])

    begin_time = t1 = time.time()

    for step, (xb, delb) in enumerate(zip(loader, cycle(deleted_loader))):
        data_time.update((time.time() - t1) * 1e3)

        if split == 'train':
            if isinstance(dataset, IterableDataset):
                # Can't call len(loader).
                global_steps = upto * epoch_num + step + 1
            else:
                global_steps = len(loader) * epoch_num + step + 1

            if constant_lr:
                lr = constant_lr
                for param_group in opt.param_groups:
                    param_group['lr'] = lr
            elif custom_lr_lambda:
                lr_scheduler = None
                lr = custom_lr_lambda(global_steps)
                for param_group in opt.param_groups:
                    param_group['lr'] = lr
            elif lr_scheduler is None:
                t = warmups
                if warmups < 1:  # A ratio.
                    t = int(warmups * upto * epochs)

                d_model = model.embed_size
                lr = (d_model**-0.5) * min(
                    (global_steps**-.5), global_steps * (t**-1.5))
                for param_group in opt.param_groups:
                    param_group['lr'] = lr
            else:
                # We'll call lr_scheduler.step() below.
                lr = opt.param_groups[0]['lr']

        if upto and step >= upto:
            break
        if isinstance(xb, list):
            # This happens if using data.TensorDataset.
            assert len(xb) == 1, xb
            xb = xb[0]
        if isinstance(delb, list):
            # This happens if using data.TensorDataset.
            assert len(delb) == 1, delb
            delb = delb[0]

        xb = xb.float().to(train_utils.get_device(), non_blocking=True)
        delb = delb.float().to(train_utils.get_device(), non_blocking=True)

        # Forward pass, potentially through several orderings.
        xbhat = None
        delbhat = None
        model_logits = []
        model_del_logits = []
        num_orders_to_forward = 1
        if split == 'test' and nsamples > 1:
            # At test, we want to test the 'true' nll under all orderings.
            num_orders_to_forward = nsamples

        for i in range(num_orders_to_forward):
            if hasattr(model, 'update_masks'):
                # We want to update_masks even for first ever batch.
                model.update_masks()

            model_out = model(xb)
            model_del_out = model(delb)
            model_logits.append(model_out)
            model_del_logits.append(model_del_out)
            if xbhat is None:
                xbhat = torch.zeros_like(model_out)
            if delbhat is None:
                delbhat = torch.zeros_like(model_del_out)
            xbhat += model_out
            delbhat += model_del_out

        if num_orders_to_forward == 1:
            loss1 = model.nll(
                xbhat, xb, label_smoothing=label_smoothing).mean()
            loss2 = model.nll(
                delbhat, delb, label_smoothing=label_smoothing).mean()
            loss = alpha*loss1 - (1-alpha)*loss2
        else:
            # Average across orderings & then across minibatch.
            #
            #   p(x) = 1/N sum_i p_i(x)
            #   log(p(x)) = log(1/N) + log(sum_i p_i(x))
            #             = log(1/N) + logsumexp ( log p_i(x) )
            #             = log(1/N) + logsumexp ( - nll_i (x) )
            #
            # Used only at test time.
            logps1 = []  # [batch size, num orders]
            assert len(model_logits) == num_orders_to_forward, len(
                model_logits)
            for del_logits in model_logits:
                # Note the minus.
                logps1.append(
                    -model.nll(del_logits, xb, label_smoothing=label_smoothing))
            logps1 = torch.stack(logps1, dim=1)
            logps1 = logps1.logsumexp(dim=1) + torch.log(
                torch.tensor(1.0 / nsamples, device=logps1.device))
            #! delete loss
            logps2 = []  # [batch size, num orders]
            assert len(model_del_logits) == num_orders_to_forward, len(
                model_del_logits)
            for del_logits in model_del_logits:
                # Note the minus.
                logps2.append(
                    -model.nll(del_logits, delb, label_smoothing=label_smoothing))
            logps2 = torch.stack(logps2, dim=1)
            logps2 = logps2.logsumexp(dim=1) + torch.log(
                torch.tensor(1.0 / nsamples, device=logps2.device))

            loss = alpha*(-logps1).mean() - \
                (1-alpha)*(-logps2).mean()

        losses.append(loss.detach().item())

        if split == 'train':
            opt.zero_grad()
            loss.backward()
            l2_grad_norm = TotalGradNorm(model.parameters())

            opt.step()
            if lr_scheduler is not None:
                lr_scheduler.step()

            loss_bits = loss.item() / np.log(2)

            # 下面是日志打印批次
            # Number of tuples processed in this epoch so far.
            ntuples = (step + 1) * batch_size
            if use_meters:
                dur = time.time() - begin_time
                lr_meter.update(lr)
                tups_meter.update(ntuples)
                loss_meter.update(loss_bits)
                dur_meter.update(dur)
                train_throughput.update(ntuples / dur)

            if summary_writer is not None:
                wandb.log({
                    'train/lr': lr,
                    'train/tups': ntuples,
                    'train/tups_per_sec': ntuples / dur,
                    'train/nll': loss_bits,
                    'train/global_step': global_steps,
                    'train/l2_grad_norm': l2_grad_norm,
                })
                summary_writer.add_scalar('train/lr',
                                          lr,
                                          global_step=global_steps)
                summary_writer.add_scalar('train/tups',
                                          ntuples,
                                          global_step=global_steps)
                summary_writer.add_scalar('train/tups_per_sec',
                                          ntuples / dur,
                                          global_step=global_steps)
                summary_writer.add_scalar('train/nll',
                                          loss_bits,
                                          global_step=global_steps)

            if step % log_every == 0:
                if table_bits:
                    print(
                        'Epoch {} Iter {}, {} entropy gap {:.4f} bits (loss {:.3f}, data {:.3f}) {:.5f} lr, {} tuples seen ({} tup/s)'
                        .format(
                            epoch_num, step, split,
                            loss.item() / np.log(2) - table_bits,
                            loss.item() / np.log(2), table_bits, lr,
                            utils.HumanFormat(ntuples),
                            utils.HumanFormat(ntuples /
                                              (time.time() - begin_time))))
                elif not use_meters:
                    print(
                        'Epoch {} Iter {}, {} loss {:.3f} bits/tuple, {:.5f} lr'
                        .format(epoch_num, step, split,
                                loss.item() / np.log(2), lr))

        if verbose:
            print('%s epoch average loss: %f' % (split, np.mean(losses)))

        batch_time.update((time.time() - t1) * 1e3)
        t1 = time.time()
        if split == 'train' and step % log_every == 0 and use_meters:
            progress.display(step)

    if return_losses:
        return losses
    return np.mean(losses)


class NeuroCardUnlearning(NeuroCard):

    def _setup(self, config):
        self.config = config
        print('NeuroCard config:')
        pprint.pprint(config)
        os.chdir(config['cwd'])
        for k, v in config.items():
            setattr(self, k, v)

        if config['__gpu'] == 0:
            torch.set_num_threads(config['__cpu'])

        # W&B.
        # Do wandb.init() after the os.chdir() above makes sure that the Git
        # diff file (diff.patch) is w.r.t. the directory where this file is in,
        # rather than w.r.t. Ray's package dir.
        wandb_project = config['__run']
        wandb.init(name=os.path.basename(
            self.logdir if self.logdir[-1] != '/' else self.logdir[:-1]),
            sync_tensorboard=True,
            config=config,
            project=wandb_project)

        self.epoch = 0

        if isinstance(self.join_tables, int):
            # Hack to support training single-model tables.
            sorted_table_names = sorted(
                list(datasets.JoinOrderBenchmark.GetJobLightJoinKeys().keys()))
            self.join_tables = [sorted_table_names[self.join_tables]]

        # Try to make all the runs the same, except for input orderings.
        torch.manual_seed(0)
        np.random.seed(0)

        # Common attributes.
        self.loader = None
        self.join_spec = None
        join_iter_dataset = None
        table_primary_index = None

        # New datasets should be loaded here.
        assert self.dataset in ['imdb']
        if self.dataset == 'imdb':
            print('Training on Join({})'.format(self.join_tables))
            loaded_tables = []
            deleted_tables = []
            for t in self.join_tables:
                print('Loading', t)
                remain, deleted = datasets.LoadTableDynamic(
                    t, data_dir=self.data_dir, filters=self.filters, use_cols=self.use_cols)
                loaded_tables.append(remain)
                deleted_tables.append(deleted)
            if len(self.join_tables) > 1:
                join_spec, join_iter_remain_dataset, join_iter_deleted_dataset, table = self.MakeSamplerDatasetLoader(
                    loaded_tables, deleted_tables)

                self.join_spec = join_spec
                self.train_data = join_iter_remain_dataset
                self.deleted_data = join_iter_deleted_dataset

                # table_primary_index = [t.name for t in loaded_tables
                #                        ].index('title')

                # table.cardinality = datasets.JoinOrderBenchmark.GetFullOuterCardinalityOrFail(
                #     self.join_tables)
                table_primary_index = [t.name for t in loaded_tables].index(
                    self.join_spec.join_root)
                # 如果self.train_data有sampler就用sampler的join_card，否则用self.train_data.join_iter_dataset.sampler.join_card
                table.cardinality = self.train_data.sampler.join_card if hasattr(
                    self.train_data, 'sampler') else self.train_data.join_iter_dataset.sampler.join_card
                self.train_data.cardinality = table.cardinality
                print('rows in full join', table.cardinality,
                      'cols in full join', len(table.columns), 'cols:', table)
            else:
                # Train on a single table.
                table = loaded_tables[0]

        if self.dataset != 'imdb' or len(self.join_tables) == 1:
            table.data.info()
            self.train_data = self.MakeTableDataset(table)

        self.table = table
        # Provide true cardinalities in a file or implement an oracle CardEst.
        self.oracle = None
        self.table_bits = 0

        # A fixed ordering?
        self.fixed_ordering = self.MakeOrdering(table)

        model = self.MakeModel(self.table,
                               self.train_data,
                               table_primary_index=table_primary_index)
        if self.pre_model:
            model.load_state_dict(torch.load(self.pre_model))
        
        # NOTE: ReportModel()'s returned value is the true model size in
        # megabytes containing all all *trainable* parameters.  As impl
        # convenience, the saved ckpts on disk have slightly bigger footprint
        # due to saving non-trainable constants (the masks in each layer) as
        # well.  They can be deterministically reconstructed based on RNG seeds
        # and so should not be counted as model size.
        self.mb = train_utils.ReportModel(model)
        if not isinstance(model, transformer.Transformer):
            print('applying train_utils.weight_init()')
            model.apply(train_utils.weight_init)
        self.model = model

        if self.use_data_parallel:
            self.model = DataParallelPassthrough(self.model)

        wandb.watch(model, log='all')

        if self.use_transformer:
            opt = torch.optim.Adam(
                list(model.parameters()),
                2e-4,
                # betas=(0.9, 0.98),  # B in Lingvo; in Trfmr paper.
                betas=(0.9, 0.997),  # A in Lingvo.
                eps=1e-9,
            )
        else:
            if self.optimizer == 'adam':
                opt = torch.optim.Adam(list(model.parameters()), 2e-4)
            else:
                print('Using Adagrad')
                opt = torch.optim.Adagrad(list(model.parameters()), 2e-4)
        print('Optimizer:', opt)
        self.opt = opt

        total_steps = self.epochs * self.max_steps
        if self.lr_scheduler == 'CosineAnnealingLR':
            # Starts decaying to 0 immediately.
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, total_steps)
        elif self.lr_scheduler == 'OneCycleLR':
            # Warms up to max_lr, then decays to ~0.
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=2e-3, total_steps=total_steps)
        elif self.lr_scheduler is not None and self.lr_scheduler.startswith(
                'OneCycleLR-'):
            warmup_percentage = float(self.lr_scheduler.split('-')[-1])
            # Warms up to max_lr, then decays to ~0.
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=2e-3,
                total_steps=total_steps,
                pct_start=warmup_percentage)
        elif self.lr_scheduler is not None and self.lr_scheduler.startswith(
                'wd_'):
            # Warmups and decays.
            splits = self.lr_scheduler.split('_')
            assert len(splits) == 3, splits
            lr, warmup_fraction = float(splits[1]), float(splits[2])
            self.custom_lr_lambda = train_utils.get_cosine_learning_rate_fn(
                total_steps,
                learning_rate=lr,
                min_learning_rate_mult=1e-5,
                constant_fraction=0.,
                warmup_fraction=warmup_fraction)
        else:
            assert self.lr_scheduler is None, self.lr_scheduler

        self.tbx_logger = tune_logger.TBXLogger(self.config, self.logdir)

        if self.checkpoint_to_load:
            self.LoadCheckpoint()

        self.loaded_queries = None
        self.oracle_cards = None
        if self.dataset == 'imdb' and len(self.join_tables) > 1:
            print('Loading queries from', self.queries_csv)
            queries_job_format = utils.JobToQuery(self.queries_csv)
            self.loaded_queries, self.oracle_cards = utils.UnpackQueries(
                self.table, queries_job_format)

        if config['__gpu'] == 0:
            print('CUDA not available, using # cpu cores for intra-op:',
                  torch.get_num_threads(), '; inter-op:',
                  torch.get_num_interop_threads())
        print('NeuroCard setup done.')

    def MakeSamplerDatasetLoader(self, loaded_tables, deleted_tables):
        assert self.sampler in ['fair_sampler',
                                'factorized_sampler'], self.sampler
        join_spec = join_utils.get_unlearning_join_spec(self.__dict__)
        if self.sampler == 'fair_sampler':
            klass = fair_sampler.FairSamplerIterDataset
        else:
            klass_remain = factorized_sampler.RemainFactorizedSamplerIterDataset
            klass_deleted = factorized_sampler.DeletedFactorizedSamplerIterDataset
        join_iter_remain_dataset = klass_remain(
            loaded_tables,
            copy.deepcopy(join_spec),
            sample_batch_size=self.sampler_batch_size,
            disambiguate_column_names=True,
            # Only initialize the sampler if training.
            initialize_sampler=self.checkpoint_to_load is None,
            save_samples=self._save_samples,
            load_samples=self._load_samples)
        join_iter_deleted_dataset = klass_deleted(
            deleted_tables,
            copy.deepcopy(join_spec),
            sample_batch_size=self.sampler_batch_size,
            disambiguate_column_names=True,
            # Only initialize the sampler if training.
            initialize_sampler=self.checkpoint_to_load is None,
            save_samples=self._save_samples,
            load_samples=self._load_samples)

        table = common.ConcatTables(loaded_tables,
                                    self.join_keys,
                                    sample_from_join_dataset=join_iter_remain_dataset)

        if self.factorize:
            join_iter_remain_dataset = common.FactorizedSampleFromJoinIterDataset(
                join_iter_remain_dataset,
                base_table=table,
                factorize_blacklist=self.dmol_cols if self.num_dmol else
                self.factorize_blacklist if self.factorize_blacklist else [],
                word_size_bits=self.word_size_bits,
                factorize_fanouts=self.factorize_fanouts)
            join_iter_deleted_dataset = common.FactorizedSampleFromJoinIterDataset(
                join_iter_deleted_dataset,
                base_table=table,
                factorize_blacklist=self.dmol_cols if self.num_dmol else
                self.factorize_blacklist if self.factorize_blacklist else [],
                word_size_bits=self.word_size_bits,
                factorize_fanouts=self.factorize_fanouts)

        return join_spec, join_iter_remain_dataset, join_iter_deleted_dataset, table

    def _train(self):
        print('NeuroCard training...')
        if self.checkpoint_to_load or self.eval_join_sampling:
            self.model.model_bits = 0
            results = self.evaluate(self.num_eval_queries_at_checkpoint_load,
                                    done=True)
            self._maybe_check_asserts(results, returns=None)
            return {
                'epoch': 0,
                'done': True,
                'results': results,
            }

        for _ in range(min(self.epochs - self.epoch,
                           self.epochs_per_iteration)):
            if self.mode == 'negatgrad':
                mean_epoch_train_loss = RunNegativeGradEpoch(
                    'train',
                    self.model,
                    self.opt,
                    upto=self.max_steps if self.dataset == 'imdb' else None,
                    remain_data=self.train_data,
                    deleted_data=self.deleted_data,
                    val_data=self.train_data,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_scheduler,
                    custom_lr_lambda=self.custom_lr_lambda,
                    label_smoothing=self.label_smoothing,
                    alpha=self.alpha)
            self.epoch += 1
        self.model.model_bits = mean_epoch_train_loss / np.log(2)

        if self.checkpoint_every_epoch:
            self._simple_save()

        done = self.epoch >= self.epochs
        results = self.evaluate(
            max(self.num_eval_queries_at_end,
                self.num_eval_queries_per_iteration)
            if done else self.num_eval_queries_per_iteration, done)

        returns = {
            'epochs': self.epoch,
            'done': done,
            'avg_loss': self.model.model_bits - self.table_bits,
            'train_bits': self.model.model_bits,
            'train_bit_gap': self.model.model_bits - self.table_bits,
            'results': results,
        }

        if self.compute_test_loss:
            returns['test_bits'] = np.mean(
                run_epoch(
                    'test',
                    self.model,
                    opt=None,
                    train_data=self.train_data,
                    val_data=self.train_data,
                    batch_size=1024,
                    upto=None if self.dataset != 'imdb' else 20,
                    log_every=200,
                    table_bits=self.table_bits,
                    return_losses=True,
                )) / np.log(2)
            self.model.model_bits = returns['test_bits']
            print('Test bits:', returns['test_bits'])

        if done:
            self._maybe_check_asserts(results, returns)

        return returns

    def _save(self, tmp_checkpoint_dir):
        if self.checkpoint_to_load or not self.save_checkpoint_at_end:
            return {}
        self.join_spec
        unlearning_model_folder = os.path.join(
            'models', self.join_spec.join_name)
        if not os.path.exists(unlearning_model_folder):
            os.makedirs(unlearning_model_folder)
        json.dump(self.join_spec.filters, open(os.path.join(
            unlearning_model_folder, '0-filter.json'), 'w'))

        # NOTE: see comment at ReportModel() call site about model size.
        if self.fixed_ordering is None:
            if self.seed is not None:
                PATH = '{}/{}-{:.1f}MB-model{:.3f}-{}-{}epochs-seed{}.pt'.format(unlearning_model_folder,
                                                                                 self.dataset, self.mb, self.model.model_bits,
                                                                                 self.model.name(), self.epoch, self.seed)
            else:
                PATH = '{}/{}-{:.1f}MB-model{:.3f}-{}-{}epochs-seed{}-{}.pt'.format(unlearning_model_folder,
                                                                                    self.dataset, self.mb, self.model.model_bits,
                                                                                    self.model.name(), self.epoch, self.seed, time.time())
        else:
            PATH = '{}/{}-{:.1f}MB-model{:.3f}-{}-{}epochs-seed{}-order{}.pt'.format(unlearning_model_folder,
                                                                                     self.dataset, self.mb, self.model.model_bits, self.model.name(),
                                                                                     self.epoch, self.seed,
                                                                                     str(self.order_seed) if self.order_seed is not None else
                                                                                     '_'.join(map(str, self.fixed_ordering))[:60])

        if self.dataset == 'imdb':
            tuples_seen = self.bs * self.max_steps * self.epochs
            PATH = PATH.replace(
                '-seed', '-{}tups-seed'.format(utils.HumanFormat(tuples_seen)))

            if len(self.join_tables) == 1:
                PATH = PATH.replace('imdb',
                                    'indep-{}'.format(self.join_tables[0]))

        torch.save(self.model.state_dict(), PATH)
        wandb.save(PATH)
        print('Saved to:', PATH)
        return {'path': PATH}
