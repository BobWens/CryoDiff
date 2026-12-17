import numpy as np
import mrcfile, os
def parse_map(map_file):
    import mrcfile
    mrc = mrcfile.open(map_file, 'r')
    voxel_size = np.asarray(
        [mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=np.float32)
    cella = (mrc.header.cella.x, mrc.header.cella.y, mrc.header.cella.z)
    origin = np.asarray([mrc.header.origin.x, mrc.header.origin.y,
                        mrc.header.origin.z], dtype=np.float32)
    start_xyz = np.asarray(
    [mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart], dtype=np.float32)

    map = np.asfarray(mrc.data.copy(), dtype=np.float32)

    mrc.close()
    nxyz = np.asarray([map.shape[0], map.shape[1],
                    map.shape[2]], dtype=np.int32)
    size = [int(np.ceil(cella[i])) for i in range(3)]
    info = dict()
    info['cella'] = cella
    info['voxel_size'] = voxel_size
    info['map_shape'] = nxyz
    info['origin'] = origin
    info['xyz_start'] = start_xyz
    info['size'] = size
    return map, info

def get_grid_and_var_grid(map_file,):
    """
    return grid, var_grid, info
    """

    var_map_file = map_file.replace('.ccp4', '_var.ccp4')

    grid, info = parse_map(map_file)
    var_grid, _ = parse_map(var_map_file)
    return grid, var_grid, info

def get_grid(map_file):
    """
    return grid, info
    """
    grid, info = parse_map(map_file)
    return grid, info


def get_resample_map(map_file, out_file,):
    import subprocess
    pdb_id = map_file.split('/')[-1].split('.')[0]
    chimera_script = open(f'{os.path.dirname(out_file)}/{pdb_id}_chimera_exe.cmd', 'w')
    #volume #1 style surface region 0,0,0,131,159,145 step 1
    _, info = parse_map(map_file)
    size = info['size']
    origin = np.multiply(info['voxel_size'], info['xyz_start'])
    chimera_script.write('volume showPlane false\n'
                        'open ' + map_file + '\n'
                        f'vop new 0.mrc size {size[0]},{size[1]},{size[2]} gridSpacing 1. origin {origin[2]},{origin[1]},{origin[0]}' + '\n'
                        'vop resample #0 onGrid #1' + '\n'
                        'volume #2' + ' save ' +
                        str(out_file) + '\n'
                        'close all'
                        )
    chimera_script.close()
    import shutil
    CHIMERA_PATH = shutil.which('chimera')
    output = subprocess.check_output(
        [CHIMERA_PATH, '--nogui', chimera_script.name])
    return output


def get_shift_map(map_file, out_file):


    with mrcfile.open(map_file, 'r+') as mrc:
        data = np.asarray(mrc.data, dtype=np.float32)
        origin = np.asarray([mrc.header.origin.x, mrc.header.origin.y,
                            mrc.header.origin.z], dtype=np.float32)

    shift = [origin[i] - round(origin[i]) for i in range(2,-1,-1) ]
    import scipy.ndimage as nd
    data = nd.shift(data, shift=shift, mode='nearest')
    with mrcfile.new(out_file, overwrite=True) as mrc:
        mrc.set_data(data)
        mrc.header.origin = (0,0,0)
        mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart = [round(origin[i]) for i in range(3)]
        mrc.voxel_size = (1,1,1)
        
        
def get_emready_grid(map_file, out_dir):
    out_file = os.path.join(out_dir, 
                            os.path.basename(map_file).replace('.ccp4', '_emready.mrc'))
    get_resample_map(map_file, out_file)
    get_shift_map(out_file, out_file)
    grid, info = parse_map(out_file)
    return grid, info
