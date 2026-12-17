import numpy as np
# import torch
import mrcfile
from scipy import ndimage

import os

class SplitMapAndSelectItem:
    def __init__(self, map, box_size, core_size, threshold):
        self.map_size = np.shape(map)
        self.pad_map = np.full((
                                self.map_size[0] + 2*box_size, 
                                self.map_size[1] + 2*box_size,
                                self.map_size[2]+2*box_size), 0, dtype=np.float32)
        self.pad_map[box_size:-box_size, box_size:-box_size, box_size:-box_size] = map
        self.threshold = threshold

        self.box_size = box_size
        self.core_size = core_size
        assert ( box_size - core_size ) % 2 == 0
        self.edge_size = (box_size - core_size)//2
        start_point = box_size - int((box_size - core_size) / 2)
        self.cur_x, self.cur_y, self.cur_z = start_point, start_point, start_point

        self.keep_list = []
        self.total_list = []
        self.cord_list = []
        self.i = 0
    def __iter__(self):

        return self
    def __next__(self):
        box_type = None
        if (self.cur_z + (self.box_size - self.core_size) / 2 >= self.map_size[2] + self.box_size):
            raise StopIteration
        next_box = self.pad_map[
                                self.cur_x:self.cur_x + self.box_size,
                                self.cur_y:self.cur_y + self.box_size, 
                                self.cur_z:self.cur_z + self.box_size]

        self.cur_x += self.core_size
        if (self.cur_x + (self.box_size - self.core_size) / 2 >= self.map_size[0] + self.box_size):
            self.cur_y += self.core_size
            self.cur_x = self.box_size - int((self.box_size - self.core_size) / 2)
            if (self.cur_y + (self.box_size - self.core_size) / 2 >= self.map_size[1] + self.box_size):
                self.cur_z += self.core_size
                self.cur_y = self.box_size - int((self.box_size - self.core_size) / 2)
                self.cur_x = self.box_size - int((self.box_size - self.core_size) / 2)
                
        box_type = 'none'
        if np.all(next_box < self.threshold):
            box_type = 'none'
        else:            
            box_type = 'atom'
            self.keep_list.append(self.i)
            self.cord_list.append((self.cur_x, self.cur_y, self.cur_z))
        self.total_list.append(self.i)
        self.i = self.i + 1
        return next_box, box_type
    
class Preprocesser:
    
    def __init__(self, box_dir, thred=None):
        self.box_dir = box_dir
        self.thred = thred
        
        import shutil

        self.chimera_path = shutil.which("chimera")
        try:
            assert not os.path.exists(box_dir)
        except:
            self.box_dir += '_'
            self.box_dir += str(np.random.randint(10000))
        os.makedirs(self.box_dir, exist_ok=True)
        
    def parse_map(self, map_file, precentile=99.999):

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
        size = [int(np.ceil(cella[i])) for i in range(3)]
        info = dict()
        info['cella'] = cella
        info['voxel_size'] = voxel_size
        info['map_shape'] = nxyz
        info['origin'] = origin
        info['size'] = size
        info['xyz_start'] = start_xyz

        return map, info
        



    def get_resample_map(self, map_file, out_file,):
        import subprocess
        pdb_id = map_file.split('/')[-1].split('.')[0]
        chimera_script = open(f'{self.box_dir}/{pdb_id}_chimera_exe.cmd', 'w')
        #volume #1 style surface region 0,0,0,131,159,145 step 1
        _, info = self.parse_map(map_file)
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
        output = subprocess.check_output(
            [self.chimera_path, '--nogui', chimera_script.name])
        return output


    def _split_test_map_and_save(self, task):
        assert self.box_dir is not None
        pdb_id, core_size = task
        import os
        os.makedirs(f'{self.box_dir}/box_{core_size}', exist_ok=True)
        try:
            map_file = f'{self.box_dir}/{pdb_id}_shift.mrc'
            perc = 99.999
            map, _ = self.parse_map(map_file, precentile=perc)
            if self.thred is not None:
                threshold = self.thred
            else:
                threshold = 3*np.std(map)
            split = SplitMapAndSelectItem(map, box_size=48, core_size=core_size, threshold=threshold)
            for i, (box, box_type) in enumerate(split):
                if box_type == 'atom':
                    np.save(f'{self.box_dir}/box_{core_size}/{pdb_id}_{i}.npy', box)

        except Exception as e:
            pass
                
    def split_map_and_save(self, map_file, out_dir, core_size, keep_list):
        import os
        mrc = mrcfile.open(map_file, 'r')
        os.makedirs(out_dir, exist_ok=True)
        map = np.asfarray(mrc.data.copy(), dtype=np.float32)
        mrc.close()
        split = SplitMapAndSelectItem(map, box_size=48, core_size=core_size, threshold=99.999)
        for i, (box, box_type) in enumerate(split):
            if i in keep_list:
                np.save(f'{out_dir}/{i}.npy', box)


    def get_shift_map(self, pdb_id, map_file=None, out_file=None):
        if map_file is None:
            map_file = f'{self.box_dir}/{pdb_id}_resample.mrc'
        if out_file is None:
            out_file = f'{self.box_dir}/{pdb_id}_shift.mrc'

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


    def get_test_box(self, task):
        
        pdb_id, core_size, map_file = task


        
        self.get_resample_map(map_file=map_file,
                        out_file=f'{self.box_dir}/{pdb_id}_resample.mrc',
                        )
        self.get_shift_map(pdb_id=pdb_id)
        self._split_test_map_and_save(task=(pdb_id, core_size))

        

def get_sim_map(map_file, pdb_file, out_file, chimera_path, res, r=1):
    import subprocess
    pdb_id = pdb_file.split('/')[-1].split('.')[0]
    chimera_script = open(f'./{pdb_id}_chimera_exe.cmd', 'w')
    chimera_script.write('volume showPlane false\n'
                        'open ' + pdb_file + '\n'
                        'open ' + map_file + '\n'
                        f'volume #1 step 1' + '\n'
                        'molmap #0 ' + str(res) + ' onGrid ' + '#1' + '\n'
                        'volume #2' + ' save ' +
                        str(out_file) + '\n'
                        'close all'
                        )
    chimera_script.close()
    output = subprocess.check_output(
        [chimera_path, '--nogui', chimera_script.name])
    os.remove(f'./{pdb_id}_chimera_exe.cmd')

    return output
