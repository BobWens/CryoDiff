import subprocess
import os

pdb_id = '8JRV'
cur_dir = os.path.dirname(os.path.abspath(__file__))
map_file = os.path.join(cur_dir, f'example/inputs/{pdb_id}.mrc')
os.makedirs(os.path.join(cur_dir, f'example/outputs_cryodiff/{pdb_id}'), exist_ok=True)

cmd = ['python', os.path.join(cur_dir, 'predict.py'), 
    '--pmdd',
    '--res', '3.3',
    '--map_file', map_file, 
    '--pdb_id', pdb_id, 
    '--out_dir', os.path.join(cur_dir, f'example/outputs_cryodiff/{pdb_id}'),
    ]

subprocess.run(cmd, check=True)

os.makedirs(os.path.join(cur_dir, f'example/outputs_modelangelo/{pdb_id}'), exist_ok=True)
cmd = ['python', os.path.join(cur_dir, 'build.py'), 
'-v', os.path.join(cur_dir, f'example/outputs_cryodiff/{pdb_id}', f'{pdb_id}.ccp4'),
'-pf', os.path.join(cur_dir, f'example/inputs/{pdb_id}_protein.fasta'),
'-o', os.path.join(cur_dir, f'example/outputs_modelangelo/{pdb_id}/'),
]

subprocess.run(cmd, check=True)