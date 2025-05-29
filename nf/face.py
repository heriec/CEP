"""Tune-integrated training script for parallel experiments."""

import collections
from functools import partial
import glob
import json
import os
import pickle
import pprint
import time

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from ray import tune
from ray.tune import logger as tune_logger
import torch
from torch import nn
from torch.utils import data
import torchquad
import wandb

from ar import common, datasets, join_utils, sql, utils
from ar.sampler import factorized_sampler, fair_sampler
import ar.train_utils as train_utils
from nf import dataUtils
from nf.model import make_nf_model


def run_epoch(split,
              model,
              opt,
              train_data,
              val_data=None,
              batch_size=100,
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
              grad_norm_clip_value=5.):
    torch.set_grad_enabled(split == 'train')
    model.train() if split == 'train' else model.eval()
    dataset = train_data if split == 'train' else val_data
    losses = []

    loader = data.DataLoader(dataset, batch_size=batch_size)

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

    for step, xb in enumerate(loader):
        data_time.update((time.time() - t1) * 1e3)

        if split == 'train':
            if isinstance(dataset, data.IterableDataset):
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
        xb = xb.float().to(train_utils.get_device(), non_blocking=True)
        log_density = model.log_prob(xb)
        loss = -torch.mean(log_density)

        losses.append(loss.detach().item())

        if split == 'train':
            opt.zero_grad()
            loss.backward()
            if grad_norm_clip_value is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_norm_clip_value)
            opt.step()
            if lr_scheduler is not None:
                lr_scheduler.step()

            loss_bits = loss.item() / np.log(2)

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


class Face(tune.Trainable):

    def setup(self, config):
        self.config = config
        print('Face config:')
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
        wandb_project = "face-job-light"
        run = wandb.init(name=os.path.basename(
            self.logdir if self.logdir[-1] != '/' else self.logdir[:-1]),
            sync_tensorboard=True,
            mode='online',
            config=config,
            project=wandb_project)
        self.run = run
        self.best_bits = np.inf
        self.eval_bits = []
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

        # New datasets should be loaded here.
        assert self.dataset in ['imdb']
        if self.dataset == 'imdb':
            print('Training on Join({})'.format(self.join_tables))
            loaded_tables = []
            for t in self.join_tables:
                print('Loading', t)
                table = datasets.LoadImdb(t, use_cols=self.use_cols)
                table.data.info()
                loaded_tables.append(table)
            if len(self.join_tables) > 1:
                join_spec, join_iter_dataset, loader, table = self.MakeSamplerDatasetLoader(
                    loaded_tables)

                self.mean, self.std = join_iter_dataset.get_mean_and_std()

                self.join_spec = join_spec
                self.train_data = join_iter_dataset
                self.loader = loader

                if hasattr(self, 'init_remain_data_sampler') and self.init_remain_data_sampler:
                    table.cardinality = self.train_data.sampler.join_card
                else:
                    join_card_file = f'{common.CACHE_DIR}/{join_spec.join_name}/join_card'
                    if os.path.exists(join_card_file):
                        table.cardinality = int(open(join_card_file).read())
                    else:
                        raise 'join_card not found'
                self.train_data.cardinality = table.cardinality
                self.cardinality = table.cardinality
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

        self.features = len(self.train_data.columns_in_join())
        model = self.MakeModel(self.num_flow_steps, self.linear_transform_type, self.features, self.hidden_features, self.num_transform_blocks,
                               self.dropout_probability, self.use_batch_norm, self.num_bins, self.tail_bound)

        # NOTE: ReportModel()'s returned value is the true model size in
        # megabytes containing all all *trainable* parameters.  As impl
        # convenience, the saved ckpts on disk have slightly bigger footprint
        # due to saving non-trainable constants (the masks in each layer) as
        # well.  They can be deterministically reconstructed based on RNG seeds
        # and so should not be counted as model size.
        self.mb = train_utils.ReportModel(model)
        self.model = model
        wandb.watch(model, log='all')

        if self.optimizer == 'adam':
            opt = torch.optim.Adam(list(model.parameters()), self.start_lr)
        else:
            print('Using Adagrad')
            opt = torch.optim.Adagrad(list(model.parameters()), self.start_lr)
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
                opt, max_lr=self.max_lr, total_steps=total_steps)
        elif self.lr_scheduler is not None and self.lr_scheduler.startswith(
                'OneCycleLR-'):
            warmup_percentage = float(self.lr_scheduler.split('-')[-1])
            # Warms up to max_lr, then decays to ~0.
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=self.max_lr,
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
        print('LR scheduler:', self.lr_scheduler)
        self.tbx_logger = tune_logger.TBXLogger(self.config, self.logdir)

        if self.checkpoint_to_load:
            self.LoadCheckpoint()
        if hasattr(self, 'pre_model') and self.pre_model:
            self.model.load_state_dict(torch.load(self.pre_model))
            print('Loaded pre_model:', self.pre_model)

        self.loaded_queries = None
        self.oracle_cards = None
        if self.dataset == 'imdb' and len(self.join_tables) > 1:
            # 替换 self.queries_csv
            self.queries_csv = self.queries_csv + '.face'
            queries_job_format = sql.JobToQuery(self.queries_csv)
            self.loaded_queries, self.oracle_cards = sql.UnpackQueries(
                self.table, queries_job_format, add_full_join_indicators=False)
            table_col_min_max = self.train_data.sampler.get_min_max()
            for t, min_max in table_col_min_max.items():
                print(f'Table col {t} min:', min_max['min'])
                print(f'Table col {t} max:', min_max['max'])

            dw = dataUtils.DataWrapper(self.table, table_col_min_max, self.mean, self.std, do_discretize=False)
            self.dw = dw
            legal_lists = dw.getLegalRangeNQuery(self.loaded_queries)
            legal_tensors = torch.tensor(legal_lists, dtype=torch.float64).to(train_utils.get_device())
            self.legal_tensors = legal_tensors
            if self.domain_informed_correction:
                range_mask = self.train_data.sampler.get_range_mask()
                self.range_norm_mask = dw.normalizeRangeMask(range_mask)
            else:
                self.range_norm_mask = None

        if config['__gpu'] == 0:
            print('CUDA not available, using # cpu cores for intra-op:',
                  torch.get_num_threads(), '; inter-op:',
                  torch.get_num_interop_threads())

    def LoadCheckpoint(self):
        all_ckpts = glob.glob(self.checkpoint_to_load)
        msg = 'No ckpt found or use tune.grid_search() for >1 ckpts.'
        assert len(all_ckpts) == 1, msg
        loaded = torch.load(all_ckpts[0])
        try:
            self.model.load_state_dict(loaded)
        except RuntimeError as e:
            # Backward compatibility: renaming.
            def Rename(state_dict):
                new_state_dict = collections.OrderedDict()
                for key, value in state_dict.items():
                    new_key = key
                    if key.startswith('embedding_networks'):
                        new_key = key.replace('embedding_networks',
                                              'embeddings')
                    new_state_dict[new_key] = value
                return new_state_dict

            loaded = Rename(loaded)

            modules = list(self.model.net.children())
            if len(modules) < 2 or not isinstance(modules[-2], nn.ReLU):
                raise e
            # Try to load checkpoints created prior to a 7/28/20 fix where
            # there's an activation missing.
            print('Try loading without ReLU before output layer.')
            modules.pop(-2)
            self.model.net = nn.Sequential(*modules)
            self.model.load_state_dict(loaded)

        print('Loaded ckpt from', all_ckpts[0])

    def MakeTableDataset(self, table):
        train_data = common.TableDataset(table)
        if self.factorize:
            train_data = common.FactorizedTable(
                train_data, word_size_bits=self.word_size_bits)
        return train_data

    def MakeSamplerDatasetLoader(self, loaded_tables):
        assert self.sampler in ['fair_sampler',
                                'factorized_sampler'], self.sampler
        join_spec = join_utils.get_join_spec(self.__dict__)
        if self.sampler == 'fair_sampler':
            klass = fair_sampler.FairSamplerIterDataset
        else:
            klass = factorized_sampler.FactorizedSamplerIterDataset
        join_iter_dataset = klass(
            loaded_tables,
            join_spec,
            sample_batch_size=self.sampler_batch_size,
            disambiguate_column_names=True,
            # Only initialize the sampler if training.
            initialize_sampler=self.init_full_data_sampler,
            save_samples=self._save_samples,
            load_samples=self._load_samples,
            do_discretize=False,
            add_full_join_indicators=False,
            add_full_join_fanouts=False,
            do_normalizing=True,  # only for nf
        )

        table = common.ConcatTables(loaded_tables,
                                    self.join_keys,
                                    sample_from_join_dataset=join_iter_dataset)

        loader = data.DataLoader(join_iter_dataset,
                                 batch_size=self.bs,
                                 num_workers=self.loader_workers,
                                 worker_init_fn=lambda worker_id: np.random.
                                 seed(np.random.get_state()[1][0] + worker_id),
                                 pin_memory=True)
        return join_spec, join_iter_dataset, loader, table

    def MakeModel(self, num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks,
                  dropout_probability, use_batch_norm, num_bins, tail_bound):

        flow = make_nf_model(num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks,
                             dropout_probability, use_batch_norm, num_bins, tail_bound)
        flow = flow.to(train_utils.get_device())
        return flow

    def MakeVEGAS(self, model, max_iterations=20):
        torch.set_default_tensor_type('torch.cuda.DoubleTensor')
        z = self.dw.getLegalRangeQuery([[], [], []])
        print(z)
        full_integration_domain = torch.tensor(z, dtype=torch.float64)
        domain_starts = full_integration_domain[:, 0]
        domain_sizes = full_integration_domain[:, 1] - domain_starts
        v = os.path.join(common.CACHE_DIR, self.join_spec.join_name, f"vegas.pickle")
        # if os.path.exists(v):
        #     f = open(v, 'rb')
        #     target_map = pickle.load(f)
        #     f.close()
        #     return target_map, domain_starts, domain_sizes
        vegas = torchquad.VEGAS()
        N = (self.cube ** self.features) * self.cube_sample_num

        def f_batch(inp, flow):
            with torch.no_grad():
                inp = inp.cuda()
                # print("inp is ", inp)
                st = time.time()
                prob_list = flow.log_prob(inp.float())
                prob_list = prob_list.double()
                prob_list = torch.exp(prob_list)
                en = time.time()
                return prob_list

        st = time.time()
        result = vegas.integrate(partial(f_batch, flow=model), dim=self.features,
                                 N=N * max_iterations,
                                 integration_domain=full_integration_domain,
                                 use_warmup=True,
                                 use_grid_improve=True,
                                 max_iterations=max_iterations)
        en = time.time()
        print("Took ", en - st)
        print(result)

        print('result is ', result)
        target_map = vegas.map
        f = open(os.path.join(common.CACHE_DIR, self.join_spec.join_name, f"vegas.pickle"), 'wb')
        pickle.dump(target_map, f)
        return target_map, domain_starts, domain_sizes

    def _simple_save(self):
        path = os.path.join(
            wandb.run.dir, 'model-{}-{}.h5'.format(self.epoch,
                                                   '-'.join(self.join_tables)))
        torch.save(self.model.state_dict(), path)
        wandb.save(path)
        return path

    def step(self):
        if self.checkpoint_to_load:
            self.model.model_bits = 0
            results = self.evaluate(self.num_eval_queries_at_checkpoint_load)
            self._maybe_check_asserts(results, returns=None)
            return {
                'epoch': 0,
                'done': True,
                'results': results,
            }

        for _ in range(min(self.epochs - self.epoch,
                           self.epochs_per_iteration)):
            mean_epoch_train_loss = run_epoch(
                'train',
                self.model,
                self.opt,
                upto=self.max_steps if self.dataset == 'imdb' else None,
                train_data=self.train_data,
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
                custom_lr_lambda=self.custom_lr_lambda)
            self.epoch += 1
        self.model.model_bits = mean_epoch_train_loss / np.log(2)

        if self.checkpoint_every_epoch:
            self._simple_save()

        done = self.epoch >= self.epochs
        results = self.evaluate(max(self.num_eval_queries_at_end, self.num_eval_queries_per_iteration))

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
        self.save_result_json(returns)
        return returns

    def _maybe_check_asserts(self, results, returns):
        if self.asserts:
            # asserts = {key: val, ...} where key either exists in "results"
            # (returned by evaluate()) or "returns", both defined above.
            error = False
            message = []
            for key, max_val in self.asserts.items():
                if key in results:
                    if results[key] >= max_val:
                        error = True
                        message.append(str((key, results[key], max_val)))
                elif returns[key] >= max_val:
                    error = True
                    message.append(str((key, returns[key], max_val)))
            assert not error, '\n'.join(message)

    def save_checkpoint(self, tmp_checkpoint_dir):
        if self.checkpoint_to_load or not self.save_checkpoint_at_end:
            return {}
        tmp_checkpoint_dir = self.run.dir
        PATH = f'{tmp_checkpoint_dir}/tmp.pt'
        self.eval_bits.append(self.model.model_bits)
        if self.best_bits > self.model.model_bits:
            self.best_bits = self.model.model_bits
            print("test best bits:", self.best_bits)
            torch.save(self.model.state_dict(), PATH)
        done = self.epoch >= self.epochs
        if done:
            # NOTE: see comment at ReportModel() call site about model size.
            best_path = PATH
            if self.seed is not None:
                PATH = 'models/{}-face-{:.1f}MB-model{:.3f}-{}epochs-seed{}.pt'.format(
                    self.dataset, self.mb, self.best_bits, self.epoch, self.seed)
            else:
                PATH = 'models/{}-face-{:.1f}MB-model{:.3f}-{}epochs-seed{}-{}.pt'.format(
                    self.dataset, self.mb, self.best_bits, self.epoch, self.seed, time.time())

            if self.dataset == 'imdb':
                tuples_seen = self.bs * self.max_steps * self.epochs
                PATH = PATH.replace(
                    '-seed', '-{}tups-seed'.format(utils.HumanFormat(tuples_seen)))

                if len(self.join_tables) == 1:
                    PATH = PATH.replace('imdb',
                                        'indep-{}'.format(self.join_tables[0]))
            import shutil
            shutil.copy(best_path, PATH)
            print('Saved to:', PATH)
            wandb.save(PATH)
        # 绘制eval_bits曲线
        plt.plot(self.eval_bits)
        plt.xlabel('epoch')
        plt.ylabel('eval_bits')
        plt.title('eval_bits')
        plt.savefig(f'{tmp_checkpoint_dir}/eval_bits.png')

        return {'path': PATH}

    def stop(self):
        self.tbx_logger.flush()
        self.tbx_logger.close()

    def log_result(self, results):
        psamples = {}
        # When we run > 1 epoch in one tune "iter", we want TensorBoard x-axis
        # to show our real epoch numbers.
        results['iterations_since_restore'] = results[
            'training_iteration'] = self.epoch
        for k, v in results['results'].items():
            if 'psample' in k:
                psamples[k] = v
        wandb.log(results)
        self.tbx_logger.on_result(results)
        self.tbx_logger._file_writer.add_custom_scalars_multilinechart(
            map(lambda s: 'ray/tune/results/{}'.format(s), psamples.keys()),
            title='psample')

    def ErrorMetric(self, est_card, card):
        if isinstance(est_card, torch.FloatTensor) or isinstance(est_card, torch.IntTensor):
            est_card = est_card.cpu().detach().numpy()
        if isinstance(est_card, torch.Tensor):
            est_card = est_card.cpu().detach().numpy()
        est_card = float(est_card)
        card = float(card)
        if card == 0 and est_card != 0:
            return est_card
        if card != 0 and est_card == 0:
            return card
        if card == 0 and est_card == 0:
            return 1.0
        return max(est_card / card, card / est_card)

    def BatchErrorMetrix(self, est_list, oracle_list):
        ret = np.zeros(len(est_list))
        ID = 0
        for est, real in zip(est_list, oracle_list):
            ret[ID] = self.ErrorMetric(est, real)
            ID = ID + 1
        return ret

    def evaluate(self, num_queries, num_iterations=3, alpha=0.5, beta=0.5):
        num_queries = min(len(self.loaded_queries), num_queries)
        model = self.model
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        target_map, domain_starts, domain_sizes = self.MakeVEGAS(model)
        res = []

        def f_batch(inp, flow):
            with torch.no_grad():
                inp = inp.cuda()
                st = time.time()
                prob_list = flow.log_prob(inp.float())
                prob_list = prob_list.double()
                prob_list = torch.exp(prob_list)
                en = time.time()
                return prob_list
        N = (self.cube ** self.features) * self.cube_sample_num
        z = torchquad.BatchMulVEGAS()
        z.setValues(partial(f_batch, flow=model),
                    dim=self.features,
                    alpha=alpha,
                    beta=beta,
                    N=N * num_iterations,
                    n=num_queries,
                    iterations=num_iterations,
                    integration_domains=self.legal_tensors,
                    rng=None,
                    seed=1234,
                    reuse_sample_points=True,
                    target_map=target_map,
                    target_domain_starts=domain_starts,
                    target_domain_sizes=domain_sizes,
                    input_range=self.range_norm_mask,
                    )
        res.append(z.integrate())

        res = torch.cat(tuple(res)).cpu().numpy()
        FULL_SIZE = self.cardinality
        res = res * FULL_SIZE
        res = res.astype(np.int64)
        results = {}
        est = "face"
        errs = self.BatchErrorMetrix(res, self.oracle_cards)
        results['errors'] = [float(item) for item in errs]
        results[est + '_max'] = np.max(errs)
        results[est + '_p75'] = np.quantile(errs, 0.75)
        results[est + '_p99'] = np.quantile(errs, 0.99)
        results[est + '_p95'] = np.quantile(errs, 0.95)
        results[est + '_median'] = np.median(errs)

        df = pd.DataFrame({
            # 'dur_ms': pd.Series(est.query_dur_ms),
            'errs': pd.Series(errs),
            'true_cards': pd.Series(self.oracle_cards),
            'est_cards': pd.Series(res)
        })
        ul_method_part = f"_{self.ul_method}" if hasattr(
            self, 'ul_method') and self.ul_method else ""
        csv_file = f'face_{str(est)}{ul_method_part}.csv'
        csv_path = os.path.join(
            common.CACHE_DIR, self.join_spec.join_name, csv_file)
        df.to_csv(csv_path, index=False)

        print(est, "max", np.max(errs), "99th", np.quantile(errs, 0.99), "95th", np.quantile(errs, 0.95), "median", np.quantile(errs, 0.5))

        return results

    def save_result_json(self, returns):
        result_file = f"result_face__{self.epochs}.json"
        result_path = os.path.join(
            common.CACHE_DIR, self.join_spec.join_name, result_file)
        pre_results = {}
        if os.path.exists(result_path):
            with open(result_path, "r") as f:
                pre_results = json.load(f) if self.epoch > 1 else {}

        pre_results[self.epoch] = returns
        with open(result_path, "w") as f:
            json.dump(pre_results, f, indent=4)
