import os
import torch
import numpy as np
from torch import nn
import logging
from torch import FloatTensor as FT
from torch.autograd import Variable as V
import torch.backends.cudnn as cudnn
from diffusion import Diffusion
from utils import box2map_2
from ddpm import DDPMSampler
from utils import parse_map, predict_q_map_voxel
from preprocess import Preprocesser
import time

        

def setup_logger(res_dir):
    logger = logging.getLogger('experiment_logger')
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        file_handler = logging.FileHandler(os.path.join(res_dir, 'pred.log'))
        file_handler.setLevel(logging.DEBUG)
        formatter = logging.Formatter('%(message)s')
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger

@torch.no_grad()
def generate(
    model,
    images,
    opt,
    sampler_name="ddpm",
    n_inference_steps=50,
    device=None,
    tqdm_bar=None,
):
    number_training_steps = opt['num_training_steps']
    beta_start = opt['beta_start']
    beta_end = opt['beta_end']

    if sampler_name == "ddpm":
        sampler = DDPMSampler(num_training_steps=number_training_steps, 
                              beta_start=beta_start, 
                              beta_end=beta_end)#1000 steps
        sampler.set_inference_timesteps(n_inference_steps)
    else:
        raise ValueError("Unknown sampler value %s. ")

    latents = torch.randn(images.shape, device=images.device, dtype=images.dtype)
    latents = latents.to(device)
    timesteps = sampler.timesteps
    for _, timestep in enumerate(timesteps):
        
        time_embedding = get_time_embedding(timestep).to(device)
        model_input = torch.cat((latents, images), dim=1)
        model_output = model(model_input, time_embedding)
        latents = sampler._step(timestep=timestep, 
                            latents=latents, 
                            epsilon=model_output,
                            device=device,)
        if tqdm_bar is not None:
            tqdm_bar.update(1)
        

    return latents.detach().cpu().numpy()

def get_time_embedding(timestep):
    freqs = torch.pow(10000, -torch.arange(start=0, end=16, dtype=torch.float32) / 16) 
    x = torch.tensor([timestep], dtype=torch.float32)[:, None] * freqs[None]  
    return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)


def parse_logfile(log_file, opt={}):
    lines = open(log_file, 'r').readlines()

    if opt is None:
        opt = {}

    line1 = [line for line in lines if 'number of heads:' in line][0]
    num_heads = int(line1.strip().split()[-1])
    line2 = [line for line in lines if 'number of embedding dimensions:' in line][0]
    num_embedding_dimensions = int(line2.strip().split()[-1])
    opt['num_heads'] = num_heads
    opt['num_embedding_dimensions'] = num_embedding_dimensions
    opt['model_name'] = 'diffusion'


    line3 = [line for line in lines if 'beta_start:' in line][0]
    beta_start = float(line3.strip().split()[-1])
    line4 = [line for line in lines if 'beta_end:' in line][0]
    beta_end = float(line4.strip().split()[-1])
    line5 = [line for line in lines if 'number of training steps:' in line][0]
    num_training_steps = int(line5.strip().split()[-1])
    opt['beta_start'] = beta_start
    opt['beta_end'] = beta_end
    opt['num_training_steps'] = num_training_steps
    return opt



def get_keep_list(pdb_id, data_path):
    box_file_list = [f for f in os.listdir(data_path) if f.startswith(pdb_id)]
    box_file_list.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
    keep_list = [f.split('_')[-1].split('.')[0] for f in box_file_list]
    keep_list = [int(i) for i in keep_list]
    return keep_list


def write_ccp4(pre_map, out_dir, prefix, shift_map_file=None):
    import mrcfile
    import time
    start_time = time.time()
    info = parse_map(shift_map_file)
    mrc_path = f'{out_dir}/{prefix}.ccp4'
    with mrcfile.new(mrc_path, overwrite=True) as mrc:
        mrc.set_data(pre_map.astype(np.float32))
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = info['xyz_start']
        mrc.voxel_size = (1., 1., 1.)
    postprocess_time = time.time() - start_time
    return postprocess_time


def post_process(pre_list, keep_list, info, core_size, if_mask=True):
    import scipy.ndimage as nd
    import time
    start_time = time.time()
    pre_list = np.concatenate(pre_list, axis=0)
    boxsize = pre_list.shape[-1]
    pre_map = box2map_2(ana_pre = pre_list, keep_list=keep_list, info = info, core_size=core_size, box_size=boxsize)
    if if_mask:
        mask = np.where(pre_map > 0.1, 1, 0)
        # generate a ball of radius 3 around the center of the mask
        structure = nd.generate_binary_structure(rank=3, connectivity=2)
        mask = nd.binary_dilation(mask, structure=structure, iterations=2)
        pre_map = pre_map * mask

    return pre_map, time.time() - start_time


@torch.no_grad()
def evaluate_map(model, device, pdb_id, logger, opt, out_dir, map_file,
                 ):
    n_inference_steps = opt['n_inference_steps']
    batch_size = opt['batch_size']
    core_size = opt['core_size']
    var_core_size = opt['var_core_size']
    pre_processer = Preprocesser(box_dir=f'{out_dir}/tmp_flie')
    box_dir = pre_processer.box_dir
    
    if opt['thred'] is not None:
        pre_processer.thred = opt['thred']
        
    print('splitting map...')
    pre_processer.get_test_box((pdb_id, core_size, map_file))
    

    
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    import time
    start_time = time.time()
    data_path = f'{box_dir}/box_{core_size}'
    keep_list = get_keep_list(pdb_id, data_path)
    info = parse_map(f'{box_dir}/{pdb_id}_resample.mrc')
    pre_list = []
    length = len(keep_list)
    batches = [list(range(i, min(i + batch_size, length))) for i in range(0, length, batch_size)]
    logger.info(f'pdb_id: {pdb_id}, length: {length}, batches: {len(batches)}')
    print('enhanced map...')
    import tqdm
    tqdm_bar = tqdm.tqdm(total=len(batches)*n_inference_steps)
    mc_number = opt['mc_number']
    edge_size = opt['edge_size']
    
    for batch in batches:
        image = [np.load(f'{data_path}/{pdb_id}_{keep_list[batch[i]]}.npy') for i in range(len(batch))]
        image = torch.tensor(np.stack(image, axis=0)).to(device, non_blocking=True).unsqueeze_(1)
        latents = generate(model=model, 
                           images=image, 
                           sampler_name="ddpm", 
                           n_inference_steps=n_inference_steps, 
                           device=device, 
                           opt=opt,
                           tqdm_bar=tqdm_bar)
        pre_list.append(latents[:,0,:,:,:])
    tqdm_bar.close()

    pre_map, _ = post_process(pre_list=pre_list, keep_list=keep_list, info=info, core_size=core_size, if_mask=True)
    write_ccp4(pre_map, out_dir, prefix=pdb_id, shift_map_file=f'{box_dir}/{pdb_id}_shift.mrc')


    if opt['pmdd'] == True:
        
        print('monte carlo sampling...')
        pre_processer.get_test_box((pdb_id, var_core_size, map_file))
        data_path = f'{box_dir}/box_{var_core_size}'
        var_keep_list = get_keep_list(pdb_id, data_path)
        pre_processer.split_map_and_save(map_file=f'{out_dir}/{pdb_id}.ccp4', out_dir=f'{box_dir}/box_{var_core_size}_enhanced', core_size=var_core_size, keep_list=var_keep_list)
        info = parse_map(f'{box_dir}/{pdb_id}_resample.mrc')
        
        variance_list = []
        ensemble_list = [[] for _ in range(mc_number)]
        length = len(var_keep_list)
        batches = [list(range(i, min(i + batch_size, length))) for i in range(0, length, batch_size)]
        tqdm_bar = tqdm.tqdm(total=len(batches)*opt['n_variance_inference_steps']*mc_number)
        
        for batch in batches:
            image = [np.load(f'{data_path}/{pdb_id}_{var_keep_list[batch[i]]}.npy') for i in range(len(batch))]
            image = torch.tensor(np.stack(image, axis=0)).to(device, non_blocking=True).unsqueeze_(1)
            tmpe = []
            for mcn in range(mc_number):
                latents = generate(model=model, 
                                   images=image, 
                                   sampler_name="ddpm", 
                                   n_inference_steps=opt['n_variance_inference_steps'], 
                                   device=device, 
                                   opt=opt,
                                    tqdm_bar=tqdm_bar)
                tmpe.append(latents[:,0,:,:,:])
                
                if opt['save_ensembles']:
                    ensemble_list[mcn].append(latents[:,0,:,:,:])

            image = np.stack([np.load(f'{box_dir}/box_{var_core_size}_enhanced/{var_keep_list[batch[i]]}.npy') for i in range(len(batch))], axis=0)
            tmpe = np.stack(tmpe, axis=0)
            var = np.mean(np.stack([np.abs(tmpe[i] - image) for i in range(mc_number)], axis=0), axis=0)
            
            variance_list.append(var)
            

        tqdm_bar.close()
        
        if opt['edge_size'] > 0:
            variance_list = [variance_list[i][:,edge_size:-edge_size,edge_size:-edge_size,edge_size:-edge_size] for i in range(len(variance_list))]
            
        var_map, _ = post_process(pre_list=variance_list, keep_list=var_keep_list, info=info, core_size=var_core_size, if_mask=False)
        write_ccp4(var_map, out_dir, prefix=f'{pdb_id}_var', shift_map_file=f'{box_dir}/{pdb_id}_shift.mrc')
        var_map_file = f'{out_dir}/{pdb_id}_var.ccp4'
        Q_map = predict_q_map_voxel(var_map, opt['res'], threshold=0.01)
        write_ccp4(Q_map, out_dir, 
                f'{pdb_id}_pmdd', 
                shift_map_file=var_map_file)
        
        if opt['save_ensembles']:
            for mcn in range(mc_number):
                ensemble_map, _ = post_process(pre_list=ensemble_list[mcn], keep_list=var_keep_list, info=info, core_size=var_core_size, if_mask=True)
                write_ccp4(ensemble_map, out_dir, 
                           f'{pdb_id}_pmdd_ensemble_{mcn}', 
                           shift_map_file=f'{box_dir}/{pdb_id}_shift.mrc')
                
    sampling_time = time.time() - start_time
    logger.info(f'{pdb_id}: sampling_time: {sampling_time}\n')
    
    os.system(f'rm -r {box_dir}')
    return None


def get_model(log_file, cp_path, n_gpus=1, opt={}):

    opt = parse_logfile(log_file, opt=opt)
    model_name = opt['model_name']
    num_heads = opt['num_heads']
    n_emd = opt['num_embedding_dimensions']


    model_state_dict_file = torch.load(cp_path, map_location=torch.device('cpu'), weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == 'diffusion':
        model = Diffusion(num_heads=num_heads, n_emd=n_emd).to(device)



    model_state_dict = model_state_dict_file['model_state_dict']
    epoch = model_state_dict_file['epoch']
    del model_state_dict_file

    new_state_dict = {}
    for k, v in model_state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    del model_state_dict

    msg = model.load_state_dict(new_state_dict, strict=True)
    torch.cuda.empty_cache()
    model = model.cuda()
    if n_gpus > 1:
        model = nn.DataParallel(model)

    model.eval()
    return model, opt



import argparse

def get_args():
    parser = argparse.ArgumentParser(description="Diffusion-based map evaluation script")

    # Path arguments
    parser.add_argument('--logfile', type=str, default=os.path.dirname(os.path.abspath(__file__)) + '/models/train.log',
                        help='Path to the training log file')
    parser.add_argument('--cp_path', type=str, default=os.path.dirname(os.path.abspath(__file__)) + '/models/diffusion_train_300.pth',
                        help='Path to the model checkpoint file')
    parser.add_argument('--out_dir', type=str,
                        help='Directory to save the results')
    parser.add_argument('--pdb_id', type=str, default='None',
                        help='PDB ID of the target structure, used as prefix of the output file name.')
    parser.add_argument('--map_file', type=str,
                        help='Path to the input map file')

    # Hyperparameters
    parser.add_argument('--pmdd', action='store_true',
                        help='Enable variance map generation during inference')
    parser.add_argument('--res', type=float, default=None,
                        help='Resolution of the input map if pmdd is enabled')
    parser.add_argument('--mc_number', type=int, default=5,
                        help='Number of Monte Carlo samples for uncertainty estimation')
    parser.add_argument('--n_variance_inference_steps', type=int, default=10,
                        help='Number of inference steps for variance calculation')
    parser.add_argument('--edge_size', type=int, default=0,
                        help='Padding size at the map edge')
    parser.add_argument('--n_inference_steps', type=int, default=20,
                        help='Number of inference steps for generation')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for inference')
    parser.add_argument('--core_size', type=int, default=16,
                        help='Core region size for processing')
    parser.add_argument('--var_core_size', type=int, default=24,
                        help='Core region size used for variance calculation')
    parser.add_argument('--save_ensembles', action='store_true',
                        help='Save the ensemble of maps for pmdd map')
    parser.add_argument('--thred', type=float, default=None,
                        help='Threshold for map selection')



    return parser.parse_args()



def main():
    args = get_args()

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.empty_cache()
    # n_gpus = torch.cuda.device_count()
    n_gpus = 1
    cudnn.benchmark = True

    model, opt = get_model(log_file=args.logfile,
                           cp_path=args.cp_path,
                           n_gpus=n_gpus)

    opt['pmdd'] = args.pmdd
    opt['res'] = args.res
    opt['mc_number'] = args.mc_number
    opt['n_variance_inference_steps'] = args.n_variance_inference_steps
    opt['edge_size'] = args.edge_size
    opt['n_inference_steps'] = args.n_inference_steps
    opt['batch_size'] = args.batch_size
    opt['core_size'] = args.core_size
    opt['var_core_size'] = args.var_core_size
    opt['save_ensembles'] = args.save_ensembles
    opt['thred'] = args.thred
    
    res_dir = args.out_dir
    os.makedirs(res_dir, exist_ok=True)
    if opt['pmdd'] == True:
        assert opt['res'] is not None, 'Resolution must be provided for pmdd mode'

    opt = parse_logfile(args.logfile, opt=opt)
    logger = setup_logger(res_dir=res_dir)
    for k, v in opt.items():
        logger.info(f'{k}: {v}')

    if args.pdb_id is None:
        pdb_id = args.pdb_id
    else:
        pdb_id = os.path.basename(args.pdb_id).split('.')[0]
    map_file = args.map_file

    os.makedirs(res_dir, exist_ok=True)

    evaluate_map(model, device, pdb_id,
                 logger=logger,
                 out_dir=res_dir,
                 map_file=map_file,
                 opt=opt)

if __name__ == "__main__":
    main()