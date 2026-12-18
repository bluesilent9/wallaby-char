"""Generate the 163-cm comparison using the production configuration limits."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from engine import Config, LIMITS, feasible, generate

output=Path(sys.argv[1])
output.mkdir(parents=True,exist_ok=True)
for size in sys.argv[2:] or 'AFMZ':
    base=Config(height=163,cup=ord(size)-65)
    config=next(replace(base,bmi=bmi) for bmi in range(base.bmi,LIMITS['bmi'][1]+1)
                if feasible(replace(base,bmi=bmi)))
    print(size, config.bmi, flush=True)
    model=generate(config,lambda *_:None)
    vertices,faces,_,joints,weights=model
    if size=='Z':
        from motion import MotionRig
        arm_indices=[i for i,name in enumerate(joints) if name.startswith(('upper_arm','forearm','hand'))]
        x,y,z=vertices.T
        chest=(abs(x)>.09)&(abs(x)<.32)&(y<-.095)&(z>.655*1.63)&(z<.82*1.63)
        assert chest.any()
        arm_influence=weights[chest][:,arm_indices].sum(axis=1)
        assert not np.any(arm_influence>.25),'Upper-arm weights leaked into the chest'
        t_pose=MotionRig(model,config).solve('tpose')
        displacement=np.linalg.norm(t_pose[chest]-vertices[chest],axis=1).max()
        assert displacement<.012,f'T-pose pulled the chest by {displacement*1000:.1f} mm'
        print(f'T-pose chest displacement at Z: {displacement*1000:.1f} mm',flush=True)
    np.savez_compressed(output/f'{size}.npz',vertices=vertices,faces=faces,bmi=config.bmi)
