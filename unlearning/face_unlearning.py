"""Tune-integrated training script for parallel experiments."""


import collections
import copy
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
from ray.tune import logger as tune_logger
import torch
import torchquad
import wandb

from ar import common, datasets, join_utils, sql, transformer, utils
from ar.sampler import factorized_sampler, fair_sampler
from ar import estimators as estimators_lib
import ar.train_utils as train_utils
from nf import dataUtils
from nf.face import Face, run_epoch
from unlearning import cep_face, freeze
from unlearning.deleted_dataset import FactorizedDeletedSamplerIterDataset
from unlearning.method import RunNegativeGradEpoch, RunProjectedGradientEpoch
from unlearning.prune import check_sparsity_face, global_prune
from unlearning.sampler import RemainFactorizedSamplerIterDataset
from unlearning.workload import filteredWorkload
from utils.logger import HiddenPrints
from utils.plt_img import plot_neuron_distribution, pplot


class FaceUnlearning(Face):

    def setup(self, config):
        self.config = config
        print('Face config:')
        pprint.pprint(config)
        os.chdir(config['cwd'])
        for k, v in config.items():
            setattr(self, k, v)

        if config['__gpu'] == 0:
            torch.set_num_threads(config['__cpu'])

        self.do_discretize = False

        # W&B.
        # Do wandb.init() after the os.chdir() above makes sure that the Git
        # diff file (diff.patch) is w.r.t. the directory where this file is in,
        # rather than w.r.t. Ray's package dir.
        run = wandb.init(
            name=self.name,
            sync_tensorboard=True,
            mode=self.mode,
            config=config,
            project=self.project)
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
        table_primary_index = None

        # New datasets should be loaded here.
        assert self.dataset in ['imdb', 'tpch']
        if self.dataset in ['imdb', 'tpch']:
            print('Training on Join({})'.format(self.join_tables))
            loaded_tables = []
            deleted_tables = []
            full_tables = []
            print('Loading...')
            remain_tables, deleted_tables, full_tables, DELETED = datasets.LoadTableByFilters(
                self.join_tables, data_dir=self.data_dir, filters=self.filters, use_cols=self.use_cols)
            _, self.full_data, _, _ = self.MakeSamplerDatasetLoader(full_tables)
            full_join_iter_dataset = self.full_data


            if len(self.join_tables) > 1:
                if self.ul_method == 'retrain':
                    join_spec, self.full_data, table = self.MakeRetrainDataset(remain_tables)
                    self.train_data = self.full_data
                    # fix: 因为不需要 离散化，所以走else，然后需要填充nan，但是这里就是为了获取mean和std，造成嵌套问题
                    # 所以这里先用 full data的mean和std
                    # self.train_data.set_mean_and_std(*self.LoadFullDatasetMeanStd(join_spec))
                    self.mean, self.std = self.train_data.get_mean_and_std()
                else:
                    join_spec, join_iter_remain_dataset, DELETED_join_iter_dataset_map, table = self.MakeSamplerDatasetLoaderFilter(
                        remain_tables, DELETED, self.full_data)
                    self.remain_tables = remain_tables

                    self.mean, self.std = self.LoadFullDatasetMeanStd(join_spec)
                    # self.mean, self.std = join_iter_remain_dataset.get_mean_and_std()

                    self.train_data = join_iter_remain_dataset
                    join_iter_remain_dataset.set_mean_and_std(self.mean, self.std)
                    for d_name, join_iter_deleted_dataset in DELETED_join_iter_dataset_map.items():
                        join_iter_deleted_dataset.set_mean_and_std(self.mean, self.std)

                    self.DELETED_join_iter_dataset_map = DELETED_join_iter_dataset_map

                self.join_spec = join_spec

                if self.init_remain_data_sampler:
                    table.cardinality = self.train_data.sampler.join_card
                else:
                    join_card_file = f'{self.cache_dir}/{join_spec.join_name}/remain/join_card'
                    if os.path.exists(join_card_file):
                        table.cardinality = int(open(join_card_file).read())
                    else:
                        raise Exception(
                            f'{join_card_file} join_card not found')
                self.cardinality = table.cardinality
                print('rows in full join', table.cardinality, type(table.cardinality),
                      'cols in full join', len(table.columns), 'cols:', table)
            else:
                # Train on a single table.
                table = loaded_tables[0]

        if len(self.join_tables) == 1 or len(self.join_tables) == 1:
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
        if not isinstance(model, transformer.Transformer):
            print('applying train_utils.weight_init()')
            model.apply(train_utils.weight_init)
        self.model = model

        if hasattr(self, 'pre_model') and self.pre_model:
            model.load_state_dict(torch.load(self.pre_model[self.join_name]))
            print('Loaded pre_model:', self.pre_model[self.join_name])

        if self.use_data_parallel:
            self.model = utils.DataParallelPassthrough(self.model)

        wandb.watch(model, log='all')

        self.MakeOptimizer(model)

        self.tbx_logger = tune_logger.TBXLogger(self.config, self.logdir)

        self.loaded_queries = None
        self.oracle_cards = None
        if len(self.join_tables) > 1:
            # 替换 self.queries_csv
            self.queries_csv  = self.queries_csv + '.face'
            print('Loading queries from', self.queries_csv)
            # 存在filters需要替换基数 self.join_spec
            self.queries_csv = filteredWorkload(
                self.queries_csv, self.join_spec)
            print('filter new queries from', self.queries_csv)
            queries_job_format = sql.JobToQuery(self.queries_csv)
            self.loaded_queries, self.oracle_cards, self.unlearning_cards = sql.UnpackQueries(
                self.table, queries_job_format, add_full_join_indicators=False)
            """
            TODO
            这里需要处理
            fine-tune传入之前的范围
            retrain是现在的范围，但是现在范围又缩小了
            我们范围裁剪怎么处理？
            
            """
            range_mask = None
            if self.ul_method == 'retrain':
                table_col_min_max = self.train_data.sampler.get_min_max()
            else:
                table_col_min_max = self.LoadFullDatasetMinMax(self.join_spec)
            if self.domain_prune:
                range_mask = self.train_data.sampler.get_range_mask()
            for t, min_max in table_col_min_max.items():
                print(f'Table col {t} min:', min_max['min'])
                print(f'Table col {t} max:', min_max['max'])

            dw = dataUtils.DataWrapper(self.table, table_col_min_max, self.mean, self.std, do_discretize=self.do_discretize, range_mask=range_mask)
            legal_lists, self.query_mask = dw.getLegalRangeNQuery(self.loaded_queries)
            legal_tensors = torch.tensor(legal_lists, dtype=torch.float64).to(train_utils.get_device())
            self.legal_tensors = legal_tensors
            self.train_data.setRangeOffsetFn(dw.pruneInput)

            # @+++ load queries_reverse
            self.queries_reverse = self.queries_reverse + '.face'
            self.queries_reverse = filteredWorkload(
                self.queries_reverse, self.join_spec)
            print('filter new queries from', self.queries_reverse)
            queries_job_format_reverse = sql.JobToQuery(self.queries_reverse)
            self.queries_reverse, self.oracle_cards_reverse, self.unlearning_cards_reverse = sql.UnpackQueries(
                self.table, queries_job_format_reverse, add_full_join_indicators=False)

            legal_lists_reverse, self.query_mask_reverse = dw.getLegalRangeNQuery(self.queries_reverse)
            legal_tensors_reverse = torch.tensor(legal_lists_reverse, dtype=torch.float64).to(train_utils.get_device())
            self.legal_tensors_reverse = legal_tensors_reverse


            self.dw = dw

        if self.checkpoint_to_load:
            if self.ul_method == 'ssd':
                check_sparsity_face(self.model)
                cep_face.modify_weight(self.model, self.train_data, self.DELETED_join_iter_dataset_map, self.join_spec.join_name, self.rate, self.dw.pruneInput)
                check_sparsity_face(self.model)
            self.LoadCheckpoint()

        if config['__gpu'] == 0:
            print('CUDA not available, using # cpu cores for intra-op:',
                  torch.get_num_threads(), '; inter-op:',
                  torch.get_num_interop_threads())
        print('NeuroCard setup done.')
        self.start_time = time.time()
        self.train_time = 0


    def LoadFullDatasetMeanStd(self, join_spec):
        join_name = join_spec.join_name
        split = join_name.split('-')
        folder_name = '-'.join([split[0], split[1], split[3]]) if len(split) > 4 else '-'.join([split[0], split[2]])
        mean_file = os.path.join(self.cache_dir, folder_name, f'{self.do_discretize}_mean.npy')
        std_file = os.path.join(self.cache_dir, folder_name, f'{self.do_discretize}_std.npy')
        if os.path.exists(mean_file) and os.path.exists(std_file):
            mean = np.load(mean_file)
            std = np.load(std_file)
            print('Loaded full dataset mean and std from:', mean_file, std_file)
            return mean, std
        raise FileNotFoundError("Full dataset mean and std files not found: {}, {}".format(mean_file, std_file))
    
    def LoadFullDatasetMinMax(self, join_spec):
        join_name = join_spec.join_name
        split = join_name.split('-')
        folder_name = '-'.join([split[0], split[1], split[3]]) if len(split) > 4 else '-'.join([split[0], split[2]])
        min_max_file = os.path.join(self.cache_dir, folder_name, 'table_col_min_max.npy')
        if os.path.exists(min_max_file):
            min_max = np.load(min_max_file, allow_pickle=True).item()
            print('Loaded full dataset min and max from:', min_max_file)
            return min_max
        raise FileNotFoundError("Full dataset min and max file not found: {}".format(min_max_file))

    def MakeOptimizer(self, model):
        if self.use_transformer:
            opt = torch.optim.Adam(
                list(model.parameters()),
                self.start_lr,
                # betas=(0.9, 0.98),  # B in Lingvo; in Trfmr paper.
                betas=(0.9, 0.997),  # A in Lingvo.
                eps=1e-9,
            )
        else:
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
            self.lr_s = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, total_steps)
        elif self.lr_scheduler == 'OneCycleLR':
            # Warms up to max_lr, then decays to ~0.
            self.lr_s = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=self.max_lr, total_steps=total_steps)
        elif self.lr_scheduler is not None and self.lr_scheduler.startswith(
                'OneCycleLR-'):
            warmup_percentage = float(self.lr_scheduler.split('-')[-1])
            # Warms up to max_lr, then decays to ~0.
            self.lr_s = torch.optim.lr_scheduler.OneCycleLR(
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

    def MakeSamplerDatasetLoaderFilter(self, remain_tables, DELETED, full_data):
        assert self.sampler in ['fair_sampler',
                                'factorized_sampler'], self.sampler
        join_spec = join_utils.get_unlearning_join_spec(self.__dict__)
        if self.sampler == 'fair_sampler':
            klass = fair_sampler.FairSamplerIterDataset
        else:
            klass_remain = RemainFactorizedSamplerIterDataset
        join_iter_remain_dataset = klass_remain(
            remain_tables,
            copy.deepcopy(join_spec),
            sample_batch_size=self.sampler_batch_size,
            disambiguate_column_names=True,
            # Only initialize the sampler if training.
            initialize_sampler=self.init_remain_data_sampler,
            save_samples=self._save_samples,
            load_samples=self._load_samples,
            do_discretize=self.do_discretize,
            add_full_join_indicators=False,
            add_full_join_fanouts=False,
            do_normalizing=True,  # only for nf
        )

        # @ fanout列inject 把 full_data的set值注入
        join_iter_dataset = full_data
        for i, (ft_columns, ft_columns_type) in enumerate(zip(join_iter_dataset.combined_columns, join_iter_dataset.combined_columns_types)):
            vs = ft_columns.all_distinct_values
            join_iter_remain_dataset.combined_columns[i].InjectDistribution(
                vs)

        table = common.ConcatTables(remain_tables,
                                    self.join_keys,
                                    sample_from_join_dataset=join_iter_remain_dataset)

        # DELETED
        DELETED_join_iter_dataset_map = {}

        for d_name, deleted_tables in DELETED.items():
            join_iter_deleted_dataset = FactorizedDeletedSamplerIterDataset(
                deleted_tables,
                copy.deepcopy(join_spec),
                delete_table=d_name,
                sample_batch_size=self.sampler_batch_size,
                disambiguate_column_names=True,
                # Only initialize the sampler if training.
                initialize_sampler=self.init_deleted_data_sampler,
                save_samples=self._save_samples,
                load_samples=self._load_samples,
                do_discretize=self.do_discretize,
                add_full_join_indicators=False,
                add_full_join_fanouts=False,
                do_normalizing=True,  # only for nf
            )
            # 删除集都需要注入full分布
            join_iter_dataset = full_data
            for i, (ft_columns, ft_columns_type) in enumerate(zip(join_iter_dataset.combined_columns, join_iter_dataset.combined_columns_types)):
                vs = ft_columns.all_distinct_values
                join_iter_deleted_dataset.combined_columns[i].InjectDistribution(
                    vs)
            DELETED_join_iter_dataset_map[d_name] = join_iter_deleted_dataset

        return join_spec, join_iter_remain_dataset, DELETED_join_iter_dataset_map, table

    def MakeRetrainDataset(self, remain_tables):
        assert self.sampler in ['fair_sampler',
                                'factorized_sampler'], self.sampler
        join_spec = join_utils.get_unlearning_join_spec(self.__dict__)
        if self.sampler == 'fair_sampler':
            klass = fair_sampler.FairSamplerIterDataset
        else:
            klass_remain = RemainFactorizedSamplerIterDataset
        join_iter_remain_dataset = klass_remain(
            remain_tables,
            copy.deepcopy(join_spec),
            sample_batch_size=self.sampler_batch_size,
            disambiguate_column_names=True,
            initialize_sampler=self.init_remain_data_sampler,
            save_samples=self._save_samples,
            load_samples=self._load_samples,
            do_discretize=self.do_discretize,
            add_full_join_indicators=False,
            add_full_join_fanouts=False,
            do_normalizing=True)

        table = common.ConcatTables(remain_tables,
                                    self.join_keys,
                                    sample_from_join_dataset=join_iter_remain_dataset)

        return join_spec, join_iter_remain_dataset, table

    def MakeVEGAS(self, model, max_iterations = 20):
        torch.set_default_tensor_type('torch.cuda.DoubleTensor')
        z = self.dw.getLegalRangeQuery([[], [], []])
        print(z)
        full_integration_domain = torch.tensor(z, dtype=torch.float64)
        domain_starts = full_integration_domain[:, 0]
        domain_sizes = full_integration_domain[:, 1] - domain_starts
        v = os.path.join(self.cache_dir, self.join_spec.join_name, f"vegas.pickle")
        # if os.path.exists(v):
        #     f = open(v, 'rb')
        #     target_map = pickle.load(f)
        #     f.close()
        #     return target_map, domain_starts, domain_sizes
        vegas = torchquad.VEGAS()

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
        N = (self.cube ** self.features) * self.cube_sample_num
        with HiddenPrints():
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
        f = open(os.path.join(self.cache_dir, self.join_spec.join_name, f"vegas.pickle"), 'wb')
        pickle.dump(target_map, f)
        return target_map, domain_starts, domain_sizes

    def evaluate(self, num_queries, num_iterations=3, alpha=0.5, beta=0.5):
        num_queries = min(self.legal_tensors.size(0), num_queries)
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
        with HiddenPrints():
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
                        )
            res.append(z.integrate())

        res = torch.cat(tuple(res)).cpu().numpy()
        FULL_SIZE = self.cardinality
        res = res * FULL_SIZE
        res = res.astype(np.int64)

        result = np.zeros(len(self.unlearning_cards), dtype=np.int64)
        result[self.query_mask] = res
        res = result

        results = {}
        est = "face"
        errs = self.BatchErrorMetrix(res, self.unlearning_cards)
        results['errors'] = [float(item) for item in errs]
        results[est + '_max'] = np.max(errs)
        results[est + '_p75'] = np.quantile(errs, 0.75)
        results[est + '_p99'] = np.quantile(errs, 0.99)
        results[est + '_p95'] = np.quantile(errs, 0.95)
        results[est + '_median'] = np.median(errs)
        numerator = res - np.array(self.oracle_cards)
        denominator = np.array(self.unlearning_cards) - np.array(self.oracle_cards)
        mask = denominator != 0
        mask &= (numerator != 0)
        cuim = numerator.astype(np.float64)
        cuim[~mask] = 1.0
        cuim[mask] = cuim[mask] / denominator[mask]
        cuim_ = cuim[mask]
        results[est + '_cuim'] = [float(item) for item in cuim]
        results[est + '_cuim__0'] = np.sum(cuim_ < 0) / len(cuim_)
        results[est + '_cui'] = np.mean(np.log2(np.abs(cuim_)))

        df = pd.DataFrame({
            # 'dur_ms': pd.Series(est.query_dur_ms),
            'errs': pd.Series(errs),
            'true_cards': pd.Series(self.unlearning_cards),
            'est_cards': pd.Series(res),
            'before_cards': pd.Series(self.oracle_cards),
            'cuim': pd.Series(cuim)
        })
        ul_method_part = f"_{self.ul_method}" if hasattr(
            self, 'ul_method') and self.ul_method else ""
        csv_file = f'face_{str(est)}{ul_method_part}.csv'
        csv_path = os.path.join(
            self.cache_dir, self.join_spec.join_name, csv_file)
        df.to_csv(csv_path, index=False)

        print(est, "max", np.max(errs), "99th", np.quantile(errs, 0.99), "95th", np.quantile(errs, 0.95), "median", np.quantile(errs, 0.5))

        return results

    def evaluate_reverse(self, num_iterations=3, alpha=0.5, beta=0.5):
        num_queries = self.legal_tensors_reverse.size(0)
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
        with HiddenPrints():
            z.setValues(partial(f_batch, flow=model),
                        dim=self.features,
                        alpha=alpha,
                        beta=beta,
                        N=N * num_iterations,
                        n=num_queries,
                        iterations=num_iterations,
                        integration_domains=self.legal_tensors_reverse,
                        rng=None,
                        seed=1234,
                        reuse_sample_points=True,
                        target_map=target_map,
                        target_domain_starts=domain_starts,
                        target_domain_sizes=domain_sizes,
                        )
            res.append(z.integrate())

        res = torch.cat(tuple(res)).cpu().numpy()
        FULL_SIZE = self.cardinality
        res = res * FULL_SIZE
        res = res.astype(np.int64)

        result = np.zeros(len(self.oracle_cards_reverse), dtype=np.int64)
        result[self.query_mask_reverse] = res
        res = result

        results = {}
        est = "face"
        errs = self.BatchErrorMetrix(res, self.unlearning_cards_reverse)
        results[est + '_rel_errors_reverse'] = [float(item) for item in errs]
        results[est + '_rel_errors_reverse_max'] = np.max(errs)
        results[est + '_rel_errors_reverse_p75'] = np.quantile(errs, 0.75)
        results[est + '_rel_errors_reverse_p99'] = np.quantile(errs, 0.99)
        results[est + '_rel_errors_reverse_p95'] = np.quantile(errs, 0.95)
        results[est + '_rel_errors_reverse_median'] = np.median(errs)
        df = pd.DataFrame({
            'true_cards': pd.Series(self.unlearning_cards_reverse),
            'est_cards': pd.Series(res),
            'rel_errors': pd.Series(errs),
        })
        # series = pd.Series(est.query_dur_ms)
        print(df.describe())
        ul_method_part = f"_{self.ul_method}" if hasattr(
            self, 'ul_method') and self.ul_method else ""
        csv_file = f'{str(est)}{ul_method_part}_reverse.csv'
        csv_path = os.path.join(
            self.cache_dir, self.join_spec.join_name, csv_file)
        df.to_csv(csv_path, index=False)

        return results
    def step(self):
        print('NeuroCard training...')
        if self.checkpoint_to_load:
            self.model.model_bits = 0
            results = self.evaluate(self.num_eval_queries_at_checkpoint_load)
            results_2 = self.evaluate_reverse()
            results.update(results_2)
            self._maybe_check_asserts(results, returns=None)
            self.save_result_json(results, eval=hasattr(self, 'eval'))
            return {
                'epoch': 0,
                'done': True,
                'results': results,
            }

        # 处理一些第一次迭代才需要的操作
        if self.epoch == 0:
            if self.ul_method == 'ssd' or self.ul_method == 'freeze':
                check_sparsity_face(self.model)
                cep_face.modify_weight(self.model, self.train_data, self.DELETED_join_iter_dataset_map, self.join_spec.join_name, self.rate, self.dw.pruneInput)
                check_sparsity_face(self.model)
                # pplot(self.model, plot_neuron_distribution)
            elif self.ul_method == 'prune-synflow':
                check_sparsity_face(self.model)
                global_prune(self.model, self.train_data, self.rate, self.prune_method)
                check_sparsity_face(self.model)
                # pplot(self.model, plot_neuron_distribution)
        # iter opration
        results = {}
        start = time.time()
        for _ in range(min(self.epochs - self.epoch,
                           self.epochs_per_iteration)):
            if self.ul_method in ['fine-tune', 'retrain']:
                mean_epoch_train_loss = run_epoch(
                    'train',
                    self.model,
                    self.opt,
                    self.train_data,
                    upto=self.max_steps if len(self.join_tables) > 1 else None,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda)
            elif self.ul_method == 'negatgrad':
                mean_epoch_train_loss = RunNegativeGradEpoch(
                    'train',
                    self.model,
                    self.opt,
                    upto=self.max_steps if len(self.join_tables) > 1 else None,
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
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda,
                    alpha=self.alpha)
            elif self.ul_method == 'projected-gradient':
                mean_epoch_train_loss = RunProjectedGradientEpoch(
                    self.model,
                    self.opt,
                    full_data=self.full_data,
                    deleted_data=self.deleted_data,
                    upto=self.max_steps,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda)
            elif self.ul_method == 'prune-synflow':
                mean_epoch_train_loss = run_epoch(
                    'train',
                    self.model,
                    self.opt,
                    self.train_data,
                    upto=self.max_steps if len(self.join_tables) > 1 else None,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda)
            elif self.ul_method == 'ssd':
                mean_epoch_train_loss = run_epoch(
                    'train',
                    self.model,
                    self.opt,
                    self.train_data,
                    upto=self.max_steps if len(self.join_tables) > 1 else None,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda)
            elif self.ul_method == 'freeze':
                freeze.freeze_schedule(self.model, self.epoch, self.epochs)
                mean_epoch_train_loss = run_epoch(
                    'train',
                    self.model,
                    self.opt,
                    self.train_data,
                    upto=self.max_steps if len(self.join_tables) > 1 else None,
                    batch_size=self.bs,
                    epoch_num=self.epoch,
                    epochs=self.epochs,
                    log_every=100,
                    table_bits=self.table_bits,
                    warmups=self.warmups,
                    loader=self.loader,
                    constant_lr=self.constant_lr,
                    summary_writer=self.tbx_logger._file_writer,
                    lr_scheduler=self.lr_s,
                    custom_lr_lambda=self.custom_lr_lambda)
            elif self.ul_method == 'stale':
                mean_epoch_train_loss = 1
            else:
                assert False, self.ul_method
            self.train_time += time.time() - start
            self.epoch += 1
            r = self.evaluate(max(self.num_eval_queries_at_end, self.num_eval_queries_per_iteration))
            results_2 = self.evaluate_reverse()
            results.update(results_2)
            for k, v in r.items():
                if k not in results or k == 'errors':
                    results[k] = v
                else:
                    results[k] += v
                    results[k] /= 2
        self.model.model_bits = mean_epoch_train_loss / np.log(2)

        if self.checkpoint_every_epoch:
            self._simple_save()

        done = self.epoch >= self.epochs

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
                    upto=None if len(self.join_tables) == 1 else 20,
                    log_every=200,
                    table_bits=self.table_bits,
                    return_losses=True,
                )) / np.log(2)
            self.model.model_bits = returns['test_bits']
            print('Test bits:', returns['test_bits'])
        # pplot(self.model, plot_neuron_distribution)
        if done:
            self._maybe_check_asserts(results, returns)
            print("use full time:", time.time() - self.start_time)
            print("use train time:", self.train_time)
        self.save_result_json(returns)
        return returns
    
    def LoadCheckpoint(self):
        all_ckpts = glob.glob(self.checkpoint_to_load[self.join_name])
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
            if len(modules) < 2 or not isinstance(modules[-2], torch.nn.ReLU):
                raise e
            # Try to load checkpoints created prior to a 7/28/20 fix where
            # there's an activation missing.
            print('Try loading without ReLU before output layer.')
            modules.pop(-2)
            self.model.net = torch.nn.Sequential(*modules)
            self.model.load_state_dict(loaded)

        print('Loaded ckpt from', all_ckpts[0])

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
            unlearning_model_folder = os.path.join(
                'models', self.join_spec.join_name)
            if not os.path.exists(unlearning_model_folder):
                os.makedirs(unlearning_model_folder)
            json.dump(self.join_spec.filters, open(os.path.join(
                unlearning_model_folder, '0-filter.json'), 'w'), indent=4)
            unlearning_model_folder = os.path.join(
                unlearning_model_folder, self.ul_method)
            if not os.path.exists(unlearning_model_folder):
                os.makedirs(unlearning_model_folder)

            # NOTE: see comment at ReportModel() call site about model size.
            best_path = PATH
            if self.seed is not None:
                PATH = '{}/{}-face-{:.1f}MB-model{:.3f}-{}epochs-seed{}.pt'.format(unlearning_model_folder,
                                                                                        self.dataset, self.mb, self.model.model_bits, self.epoch, self.seed)
            else:
                PATH = '{}/{}-face-{:.1f}MB-model{:.3f}-{}epochs-seed{}-{}.pt'.format(unlearning_model_folder,
                                                                                            self.dataset, self.mb, self.model.model_bits, self.epoch, self.seed, time.time())

            if len(self.join_tables) > 1:
                tuples_seen = self.bs * self.max_steps * self.epochs
                PATH = PATH.replace(
                    '-seed', '-{}tups-seed'.format(utils.HumanFormat(tuples_seen)))

            print("best eval loss:", self.best_bits)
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

    def save_result_json(self, returns, eval=False):
        result_file = self.get_method_name(eval=eval)
        result_path = os.path.join(
            self.cache_dir, self.join_spec.join_name, result_file)
        pre_results = {}
        if os.path.exists(result_path):
            with open(result_path, "r") as f:
                pre_results = json.load(f) if self.epoch > 1 else {}

        pre_results[self.epoch] = returns
        with open(result_path, "w") as f:
            json.dump(pre_results, f, indent=4)


    def get_method_name(self, eval=False):
        """Returns the method name."""
        name = f"result__{self.ul_method}_{self.epochs}_{self.dataset}"
        if self.domain_prune:
            name += "_domain_prune"
        if eval:
            name = f"eval__{name}"
        name += '.json'
        return name
