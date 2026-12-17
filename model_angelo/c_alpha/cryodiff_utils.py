import numpy as np
import mrcfile, os


def parse_map(map_file, vs=1.5, precentile=99.999):

    mrc = mrcfile.open(map_file, 'r')
    voxel_size = np.asarray(
        [mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=np.float32)
    cella = (mrc.header.cella.x, mrc.header.cella.y, mrc.header.cella.z)
    origin = np.asarray([mrc.header.origin.x, mrc.header.origin.y,
                        mrc.header.origin.z], dtype=np.float32)
    start_xyz = np.asarray(
    [mrc.header.nxstart, mrc.header.nystart, mrc.header.nzstart], dtype=np.float32)

    map = np.asfarray(mrc.data.copy(), dtype=np.float32)
    max_val = np.percentile(map, precentile)
    map = np.divide(map, max_val)
    map = np.clip(map, 0, 1)
    mrc.close()
    nxyz = np.asarray([map.shape[0], map.shape[1],
                    map.shape[2]], dtype=np.int32)
    size = [int(np.ceil(cella[i]/vs)) for i in range(3)]
    info = dict()
    info['cella'] = cella
    info['voxel_size'] = voxel_size
    info['map_shape'] = nxyz
    info['origin'] = origin
    info['size'] = size
    info['xyz_start'] = start_xyz
    return map, info

def get_resample_map(map_file, out_file, vs, chimera_path):
    import subprocess
    pdb_id = map_file.split('/')[-1].split('.')[0]
    chimera_script = open(f'{os.path.dirname(out_file)}/{pdb_id}_chimera_exe.cmd', 'w')
    #volume #1 style surface region 0,0,0,131,159,145 step 1
    _, info = parse_map(map_file, vs=vs)
    size = info['size']
    origin = np.multiply(info['voxel_size'], info['xyz_start'])
    chimera_script.write('volume showPlane false\n'
                        'open ' + map_file + '\n'
                        f'vop new 0.mrc size {size[0]},{size[1]},{size[2]} gridSpacing {vs} origin {origin[0]},{origin[1]},{origin[2]}' + '\n'
                        'vop resample #0 onGrid #1' + '\n'
                        'volume #2' + ' save ' +
                        str(out_file) + '\n'
                        'close all'
                        )
    chimera_script.close()
    output = subprocess.check_output(
        [chimera_path, '--nogui', chimera_script.name])
    os.remove(f'{os.path.dirname(out_file)}/{pdb_id}_chimera_exe.cmd')
    return info

# args.output_path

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

def get_cryodiff_resampled_grid(map_file, out_file, vs, chimera_path):
    info = get_resample_map(map_file, out_file, vs, chimera_path)
    map = np.asfarray(mrcfile.open(out_file, 'r').data).astype(np.float32)
    os.remove(out_file)
    return map, info

