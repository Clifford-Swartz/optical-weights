"""Run the frozen assessment workflow with memory-bounded model evaluation.

Only the model command is redirected. Mutate the command list in place so the
workflow's persisted command provenance records the executable actually used.
"""
from pathlib import Path
import run_packed_assessments as workflow


run_original=workflow.subprocess.run


def dispatch(command,*args,**kwargs):
    if isinstance(command,list) and len(command)>1 and Path(command[1]).name=='study_packed_layer.py' and '--model' in command:
        command[1]=str(Path(__file__).with_name('model_packed_lowmemory.py'))
    return run_original(command,*args,**kwargs)


if __name__=='__main__':
    workflow.subprocess.run=dispatch
    workflow.main()
