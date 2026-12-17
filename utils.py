import numpy as np
import mrcfile
import torch, os, joblib



def box2map_2(ana_pre, keep_list, info, core_size, box_size=40, pad=None, start_shift=0):
    csize = (ana_pre.shape[-1] - core_size) // 2
    if csize == 0:
        ana_box_list = ana_pre
    else:
        ana_box_list = ana_pre
    map_size = info['map_shape']
    if pad is None:
        pad = 0
    pad_map = np.full((map_size[0] + 2 * box_size, map_size[1] + 2 * box_size, map_size[2] + 2 * box_size), pad, dtype=np.float32)
    count_map = np.zeros_like(pad_map, dtype=np.float32)  # 用于跟踪每个位置的计数

    start_point = box_size - int((box_size - core_size) / 2) + start_shift
    cur_x, cur_y, cur_z = start_point, start_point, start_point

    i = 0
    cur_pos = 0

    while (cur_z + (box_size - core_size) / 2 < map_size[2] + box_size):
        cur = keep_list[cur_pos]
        if i == cur:
            next_ana_box = ana_box_list[cur_pos]
            # 计算重叠区域的平均值
            pad_map[cur_x:cur_x + box_size,
                     cur_y:cur_y + box_size,
                     cur_z:cur_z + box_size] += next_ana_box

            count_map[cur_x:cur_x + box_size, 
                      cur_y:cur_y + box_size, 
                      cur_z:cur_z + box_size] += 1

            cur_pos += 1
            if cur_pos >= len(keep_list):
                break
        i += 1

        cur_x += core_size
        if (cur_x + (box_size - core_size) / 2 >= map_size[0] + box_size):
            cur_y += core_size
            cur_x = start_point
            if (cur_y + (box_size - core_size) / 2 >= map_size[1] + box_size):
                cur_z += core_size
                cur_y = start_point
                cur_x = start_point

    ana_map = pad_map[box_size:-box_size, box_size:-box_size, box_size:-box_size]
    count_map = count_map[box_size:-box_size, box_size:-box_size, box_size:-box_size]

    ana_map /= np.where(count_map > 0.1, count_map, 1)

    return ana_map


def parse_map(map_file):

    mrc = mrcfile.open(map_file, 'r')
    voxel_size = np.asarray(
        [mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=np.float32)
    cella = (mrc.header.cella.x, mrc.header.cella.y, mrc.header.cella.z)
    origin = np.asarray([mrc.header.origin.x, mrc.header.origin.y,
                        mrc.header.origin.z], dtype=np.float32)
    start_xyz = np.asarray(
        [mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart], dtype=np.float32)
    map_shape = [int(np.ceil(i)) for i in cella]#voxel_size = 1
    map_shape = map_shape[::-1]
    mrc.close()
    info = dict()
    info['cella'] = cella
    info['xyz_start'] = start_xyz
    info['voxel_size'] = voxel_size
    info['origin'] = origin
    info['map_shape'] = map_shape
    return info


def get_time_embedding(timestep):
    freqs = torch.pow(10000, -torch.arange(start=0, end=16, dtype=torch.float32) / 16) 
    x = torch.tensor([timestep], dtype=torch.float32)[:, None] * freqs[None]  
    return torch.cat([torch.cos(x), torch.sin(x)], dim=-1)


def parse_logfile(log_file, opt:dict = None):
    lines = open(log_file, 'r').readlines()
    line0 = [line for line in lines if 'model_name:' in line][0]
    model_name = line0.strip().split()[-1]
    if opt is None:
        opt = {}
    if model_name == 'diffusion':
        line1 = [line for line in lines if 'number of heads:' in line][0]
        num_heads = int(line1.strip().split()[-1])
        line2 = [line for line in lines if 'number of embedding dimensions:' in line][0]
        num_embedding_dimensions = int(line2.strip().split()[-1])
        opt['num_heads'] = num_heads
        opt['num_embedding_dimensions'] = num_embedding_dimensions
        opt['model_name'] = 'diffusion'
    elif model_name == 'TailNet':
        # 'n_channels'
        line1 = [line for line in lines if 'n_channels:' in line][0]
        n_channels = int(line1.strip().split()[-1])
        opt['n_channels'] = n_channels
        opt['model_name'] = 'TailNet'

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


def predict_q_map_voxel(
    sigma_map,     # (Nx, Ny, Nz)
    resolution,
    bundle=None,
    threshold=0.01,
):
    if bundle is None:
        bundle = joblib.load(os.path.join(os.path.dirname(__file__), "iso_models.pkl"))
    models = bundle["models"]
    r_bins = bundle["r_bins"]
    shape = sigma_map.shape

    sigma_flat = sigma_map.reshape(-1)
    mask = sigma_flat > threshold
    bin_idx = np.digitize([resolution], r_bins)[0]

    model = models[bin_idx]
    Q_flat = np.zeros_like(sigma_flat)
    Q_flat[mask] = model(np.clip(sigma_flat[mask], 0., 0.3))
    Q_map = Q_flat.reshape(shape)

    return Q_map