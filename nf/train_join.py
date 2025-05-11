import datetime
import os
import time
import nflows
import numpy as np
import torch
import torch.utils
import wandb

from nf.datasets import BJAQDataset
from nf.model import load_reained_model

if __name__ == '__main__':
    GPU_ID = 1
    dataset_name = 'BJAQ'
    ID = 2

    ckpts_PATH = './models/{}/'.format(dataset_name)
    data_PATH  = './datasets/'


    """ network parameters"""
    hidden_features = 64
    num_flow_steps = 5
    train_batch_size = 512
    learning_rate = 0.0005
    monitor_interval = 5000


    anneal_learning_rate = True
    base_transform_type = 'rq-coupling'

    dropout_probability = 0
    grad_norm_clip_value = 5.
    linear_transform_type='lu'

    num_bins = 8
    num_training_steps = 400000
    num_transform_blocks = 2
    seed = 1638128
    tail_bound = 3
    use_batch_norm = False

    val_batch_size = 262144

    device = torch.device('cuda')

    run = wandb.init(
        project="nf-bjaq",
        name="{}-id{}-{}".format(dataset_name, ID, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        # config={
        #     "learning_rate": 0.02,
        #     "architecture": "CNN",
        #     "dataset": "CIFAR-100",
        #     "epochs": 10,
        # },
    )

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_default_tensor_type('torch.cuda.FloatTensor')

    # load data
    st_time = time.time()
    train_dataset = BJAQDataset(data_PATH=data_PATH, dataset_name=dataset_name, split='train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size = train_batch_size,
        shuffle=False,
        drop_last=False
    )

    val_dataset = BJAQDataset(data_PATH=data_PATH, dataset_name=dataset_name, split='train')
    val_loader = torch.utils.data.DataLoader(
        dataset=val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        drop_last=False
    )

    train_loader = list(train_loader)
    val_loader = list(val_loader)
    TRAIN_LOADER_LEN = len(train_loader)


    features = train_dataset.dim

    print('Load data took [{}] s'.format(time.time() - st_time))
    print('train loader length is [{}]'.format(TRAIN_LOADER_LEN))
    print('val loader length is [{}]'.format(len(val_loader)))

    # build model
    flow = load_reained_model(dataset_name, num_flow_steps, linear_transform_type, features, hidden_features, num_transform_blocks,
                              dropout_probability, use_batch_norm, num_bins, tail_bound)
    flow = flow.to(device)
    flow.train()

    # opt
    n_params = nflows.utils.get_num_parameters(flow)
    print('There are {} trainable parameters in this model.'.format(n_params))
    print('Parameters total size is {} MB'.format(n_params * 4 / 1024 / 1024))

    optimizer = torch.optim.Adam(flow.parameters(), lr=learning_rate)
    if anneal_learning_rate:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, np.ceil(num_training_steps / TRAIN_LOADER_LEN) , 0)

    # model train
    print('Start training...')
    best_val_score = -1e10

    num_training_steps = int(np.ceil(num_training_steps/TRAIN_LOADER_LEN) * TRAIN_LOADER_LEN)

    print('num training steps is ', num_training_steps)
    for step, xb in enumerate(train_loader):
        if step % 10000 == 0:
            print('[{}] {}/400000  {}% has finished!'.format(datetime.datetime.now(), step, 100.*step/400000))
        print('step is ', step)
        flow.train()
        optimizer.zero_grad()

        log_density = flow.log_prob(xb)
        loss = - torch.mean(log_density)
        loss.backward()
        if grad_norm_clip_value is not None:
            torch.nn.utils.clip_grad_norm_(flow.parameters(), grad_norm_clip_value)
        optimizer.step()

        if (step + 1) % monitor_interval == 0:
            flow.eval()
            with torch.no_grad():
                running_val_log_density = 0
                for j, val_batch in enumerate(val_loader):
                    if j > 10:
                        break

                    log_density_val = flow.log_prob(val_batch.to(device).detach())
                    mean_log_density_val = torch.mean(log_density_val).detach()
                    running_val_log_density += mean_log_density_val
                running_val_log_density /= len(val_loader)
                print('[{}] step now is [{:6d}] running_val_log_density is {:.4f}'.format(datetime.datetime.now(), step, running_val_log_density), end='')
            wandb.log({
                "running_val_log_density": running_val_log_density.item(),
                "step": step
            })
            if running_val_log_density > best_val_score:
                best_val_score = running_val_log_density
                print('  ## New best! ##')
                path = os.path.join(ckpts_PATH,
                                    '{}-id{}-best-val.t'.format(dataset_name, ID))
                torch.save(flow.state_dict(), path)
            else:
                print('')
        

        if (step + 1) % 20000 == 0 :
            flow.eval()
            print('[{}] save once. Step is {} best val score is {}'.format(datetime.datetime.now(), step, best_val_score))


            path = os.path.join(ckpts_PATH,
                                '{}-id{}-step-{}.t'.format(dataset_name, ID, step + 1))
            torch.save(flow.state_dict(), path)
            
        if anneal_learning_rate and (step + 1) % TRAIN_LOADER_LEN == 0:
            scheduler.step()
        wandb.log({
            "loss": loss.item(),
            "best_val_score": best_val_score,
            "lr": optimizer.param_groups[0]['lr'],
            "step": step
        })
