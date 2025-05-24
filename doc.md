# doc

## 数据结构

对项目的部分数据结构进行 mark

JoinSpec

```
JoinSpec(
    join_tables=['cast_info', 'movie_companies', 'movie_info', 'movie_keyword', 'title', 'movie_info_idx'],
    join_keys={
      'cast_info': ['movie_id'],
      'movie_companies': ['movie_id'],
      'movie_info': ['movie_id'],
      'movie_keyword': ['movie_id'],
      'title': ['id'],
      'movie_info_idx': ['movie_id']
    },
    join_clauses=['title.id=cast_info.movie_id', 'title.id=movie_companies.movie_id', 'title.id=movie_info.movie_id', 'title.id=movie_keyword.movie_id', 'title.id=movie_info_idx.movie_id'],
    join_graph=<networkx.classes.graph.Graph object at 0x7fb1672a3810>,
    join_tree=<networkx.classes.digraph.DiGraph object at 0x7fb161e8f910>,
    join_root='title',
    join_how='outer',
    join_name='job-light-a2be9f04'
)
```

UnpackQueries 的返回对象的 item

```
(
  ['movie_companies', 'title', 'movie_info_idx'],
  defaultdict(<class 'set'>, {
  'title': {'id'},
  'movie_companies': {'movie_id'},
  'movie_info_idx': {'movie_id'}
  }),
  {
    'movie_info_idx':
    {
      'cols': ['info_type_id'],
      'ops': ['='],
      'vals': ['112']
    },
    'movie_companies':
    {
      'cols': ['company_type_id'],
      'ops': ['='],
      'vals': ['2']
    }
  },
  715
)
```

Made 模型结构

```
MADE(
  (net): Sequential(
    (0): MaskedLinear(in_features=672, out_features=128, bias=True)
    (1): MaskedResidualBlock(
      (layers): ModuleList(
        (0): MaskedLinear(in_features=128, out_features=128, bias=True)
        (1): MaskedLinear(in_features=128, out_features=128, bias=True)
      )
      (dropout): Dropout(p=0.1, inplace=False)
      (activation): ReLU()
    )
    (2): MaskedResidualBlock(
      (layers): ModuleList(
        (0): MaskedLinear(in_features=128, out_features=128, bias=True)
        (1): MaskedLinear(in_features=128, out_features=128, bias=True)
      )
      (dropout): Dropout(p=0.1, inplace=False)
      (activation): ReLU()
    )
    (3): MaskedResidualBlock(
      (layers): ModuleList(
        (0): MaskedLinear(in_features=128, out_features=128, bias=True)
        (1): MaskedLinear(in_features=128, out_features=128, bias=True)
      )
      (dropout): Dropout(p=0.1, inplace=False)
      (activation): ReLU()
    )
    (4): ReLU()
    (5): MaskedLinear(in_features=128, out_features=672, bias=True)
  )
  (embeddings): ModuleList(
    (0): Embedding(12, 32)
    (1): Embedding(1836, 32)
    (2): Embedding(128, 32)
    (3): Embedding(3, 32)
    (4): Embedding(72, 32)
    (5): Embedding(1049, 32)
    (6): Embedding(128, 32)
    (7): Embedding(8, 32)
    (8): Embedding(133, 32)
    (9): Embedding(6, 32)
    (10): Embedding(2, 32)
    (11): Embedding(2, 32)
    (12): Embedding(2, 32)
    (13): Embedding(2, 32)
    (14): Embedding(2, 32)
    (15): Embedding(2, 32)
    (16): Embedding(1743, 32)
    (17): Embedding(96, 32)
    (18): Embedding(2939, 32)
    (19): Embedding(542, 32)
    (20): Embedding(6, 32)
  )
  (unk_embeddings): ParameterList(
      (0): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (1): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (2): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (3): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (4): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (5): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (6): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (7): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (8): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (9): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (10): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (11): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (12): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (13): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (14): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (15): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (16): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (17): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (18): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (19): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
      (20): Parameter containing: [torch.float32 of size 1x32 (GPU 0)]
  )
  (direct_io_layer): MaskedLinear(in_features=672, out_features=672, bias=True)
)
```

model.named_modules()

```
net.0.weight
net.0.bias
net.1.layers.0.weight
net.1.layers.0.bias
net.1.layers.1.weight
net.1.layers.1.bias
net.2.layers.0.weight
net.2.layers.0.bias
net.2.layers.1.weight
net.2.layers.1.bias
net.3.layers.0.weight
net.3.layers.0.bias
net.3.layers.1.weight
net.3.layers.1.bias
net.5.weight
net.5.bias
embeddings.0.weight
embeddings.1.weight
embeddings.2.weight
embeddings.3.weight
embeddings.4.weight
embeddings.5.weight
embeddings.6.weight
embeddings.7.weight
embeddings.8.weight
embeddings.9.weight
embeddings.10.weight
embeddings.11.weight
embeddings.12.weight
embeddings.13.weight
embeddings.14.weight
embeddings.15.weight
embeddings.16.weight
embeddings.17.weight
embeddings.18.weight
embeddings.19.weight
embeddings.20.weight
unk_embeddings.0
unk_embeddings.1
unk_embeddings.2
unk_embeddings.3
unk_embeddings.4
unk_embeddings.5
unk_embeddings.6
unk_embeddings.7
unk_embeddings.8
unk_embeddings.9
unk_embeddings.10
unk_embeddings.11
unk_embeddings.12
unk_embeddings.13
unk_embeddings.14
unk_embeddings.15
unk_embeddings.16
unk_embeddings.17
unk_embeddings.18
unk_embeddings.19
unk_embeddings.20
direct_io_layer.weight
direct_io_layer.bias
```

逆 KL 散度

```python
    def reverse_kl(self, logits, data):
        """Calculates KL(q || p), where q is the model, p is the target distribution.
        """
        nll = torch.zeros(logits.size()[0], device=logits.device)
        for i in range(self.nin):
            logits_i = self.logits_for_col(i, logits)
            Q = torch.bincount(data[:, i].to(torch.long), minlength=logits_i.size(1)).to(torch.float32)
            # Q = (Q + 1e-8) / (Q.sum() + 1e-8 * len(Q))
            # Q = torch.log(Q)
            Q = Q.log_softmax(dim=-1)
            Q = Q.unsqueeze(0).repeat(logits_i.size(0), 1)

            P = F.softmax(logits_i, dim=-1)
            P = P + 1e-8
            P = P / P.sum(dim=-1, keepdim=True)
            kl_loss = F.kl_div(Q, P, reduction='none').sum(-1)
            # kl_loss 损失太大 1120.3453~2213.8188 需要调整
            kl_loss = kl_loss.clamp(0, 10)
            assert kl_loss.size() == nll.size()
            nll += kl_loss
        return nll
```



```
Flow(
  (_transform): CompositeTransform(
    (_transforms): ModuleList(
      (0): CompositeTransform(
        (_transforms): ModuleList(
          (0): CompositeTransform(
            (_transforms): ModuleList(
              (0): RandomPermutation()
              (1): LULinear()
            )
          )
          (1): PiecewiseRationalQuadraticCouplingTransform(
            (transform_net): ResidualNet(
              (initial_layer): Linear(in_features=2, out_features=64, bias=True)
              (blocks): ModuleList(
                (0): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
                (1): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
              )
              (final_layer): Linear(in_features=64, out_features=69, bias=True)
            )
            (unconditional_transform): PiecewiseRationalQuadraticCDF()
          )
        )
      )
      (1): CompositeTransform(
        (_transforms): ModuleList(
          (0): CompositeTransform(
            (_transforms): ModuleList(
              (0): RandomPermutation()
              (1): LULinear()
            )
          )
          (1): PiecewiseRationalQuadraticCouplingTransform(
            (transform_net): ResidualNet(
              (initial_layer): Linear(in_features=3, out_features=64, bias=True)
              (blocks): ModuleList(
                (0): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
                (1): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
              )
              (final_layer): Linear(in_features=64, out_features=46, bias=True)
            )
            (unconditional_transform): PiecewiseRationalQuadraticCDF()
          )
        )
      )
      (2): CompositeTransform(
        (_transforms): ModuleList(
          (0): CompositeTransform(
            (_transforms): ModuleList(
              (0): RandomPermutation()
              (1): LULinear()
            )
          )
          (1): PiecewiseRationalQuadraticCouplingTransform(
            (transform_net): ResidualNet(
              (initial_layer): Linear(in_features=2, out_features=64, bias=True)
              (blocks): ModuleList(
                (0): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
                (1): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
              )
              (final_layer): Linear(in_features=64, out_features=69, bias=True)
            )
            (unconditional_transform): PiecewiseRationalQuadraticCDF()
          )
        )
      )
      (3): CompositeTransform(
        (_transforms): ModuleList(
          (0): CompositeTransform(
            (_transforms): ModuleList(
              (0): RandomPermutation()
              (1): LULinear()
            )
          )
          (1): PiecewiseRationalQuadraticCouplingTransform(
            (transform_net): ResidualNet(
              (initial_layer): Linear(in_features=3, out_features=64, bias=True)
              (blocks): ModuleList(
                (0): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
                (1): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
              )
              (final_layer): Linear(in_features=64, out_features=46, bias=True)
            )
            (unconditional_transform): PiecewiseRationalQuadraticCDF()
          )
        )
      )
      (4): CompositeTransform(
        (_transforms): ModuleList(
          (0): CompositeTransform(
            (_transforms): ModuleList(
              (0): RandomPermutation()
              (1): LULinear()
            )
          )
          (1): PiecewiseRationalQuadraticCouplingTransform(
            (transform_net): ResidualNet(
              (initial_layer): Linear(in_features=2, out_features=64, bias=True)
              (blocks): ModuleList(
                (0): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
                (1): ResidualBlock(
                  (linear_layers): ModuleList(
                    (0): Linear(in_features=64, out_features=64, bias=True)
                    (1): Linear(in_features=64, out_features=64, bias=True)
                  )
                  (dropout): Dropout(p=0, inplace=False)
                )
              )
              (final_layer): Linear(in_features=64, out_features=69, bias=True)
            )
            (unconditional_transform): PiecewiseRationalQuadraticCDF()
          )
        )
      )
      (5): CompositeTransform(
        (_transforms): ModuleList(
          (0): RandomPermutation()
          (1): LULinear()
        )
      )
    )
  )
  (_distribution): StandardNormal()
  (_embedding_net): Identity()
)
```