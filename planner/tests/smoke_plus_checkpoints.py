"""CPU regression: durable AV checkpoint, MP4, resume graph and guards."""
import copy, tempfile, pathlib, sys
import torch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from smoke_finite_segments import _load_package, _plan, _prompt
from comfy.nested_tensor import NestedTensor

def main():
 finite=_load_package(pathlib.Path(__file__).resolve().parents[1]); cp=finite.checkpoints
 source=_plan(); source.update(width=32,height=32,length=5,generation_seconds=5/24)
 source['timeline']['images']=[];source['timeline']['audios']=[]
 source['segment_count']=2;source['timeline']['segmentConfig']={'count':2,'segments':[{'images':[],'audios':[]},{'images':[],'audios':[]}]}
 prompts='\n--- SEGMENT ---\n'.join([_prompt('One'),_prompt('Two')])
 plan=finite.MiniMaxH3FiniteSegmentExpansion.execute(plan=source,segment_prompts=prompts,segment_count=2,overlap_frames=0,inject_continuity_instruction=True)[0]
 first=finite._finite_plan_for_segment(plan,1); length=first['length']
 images=torch.zeros(length,32,32,3)
 latent={'samples':NestedTensor([torch.zeros(1,24,2,2,2),torch.zeros(1,8,4,16)]),'selflift_low_resolution_carry':torch.ones(1,24,2,1,1)}
 audio={'waveform':torch.zeros(1,2,round(length/24*24000)),'sample_rate':24000}
 key=cp.compatibility(plan,True,'match')
 with tempfile.TemporaryDirectory() as tmp:
  run='plus_regression'
  cp.MiniMaxH3SegmentCheckpointSave.execute(latent,images,images,audio,plan,1,run,key,tmp)
  relative=run+'/segment_001.pt'; mp4=pathlib.Path(tmp)/run/'segment_001.mp4'
  assert mp4.stat().st_size>0
  import av
  with av.open(str(mp4)) as container: assert len(list(container.decode(video=0)))==length
  restored=cp.load(relative,key,pathlib.Path(tmp));cp.validate_resume(restored,plan,finite._finite_plan_for_segment)
  assert torch.equal(restored['state']['previous_latent']['selflift_low_resolution_carry'],latent['selflift_low_resolution_carry'])
  for a,b in zip(latent['samples'].unbind(),restored['state']['previous_latent']['samples'].unbind()): assert torch.equal(a,b)
  loaded=cp.MiniMaxH3SegmentCheckpointLoad.execute(relative,key,1,tmp)
  assert loaded[1].shape==images.shape
  common=dict(model=object(),clip=object(),vae=object(),audio_vae=object(),finite_plan=plan,sampler=object(),sigmas=torch.linspace(1,0,5),seed=999,continue_audio_latent=True,save_directory=tmp)
  graph=finite.MiniMaxH3FiniteSegmentSampler.execute(**common,resume_checkpoint=relative,save_segments=True).expand
  types=[n['class_type'] for n in graph.values()]
  assert types.count('MiniMaxH3SegmentCheckpointLoad')==1
  assert types.count('MiniMaxH3SegmentCheckpointSave')==1
  assert types.count('SamplerCustomAdvanced')==1
  try:cp.load(relative,'wrong-key',pathlib.Path(tmp))
  except ValueError:pass
  else:raise AssertionError('incompatible checkpoint accepted')
  try:cp.safe_path('../escape.pt',pathlib.Path(tmp))
  except ValueError:pass
  else:raise AssertionError('traversal accepted')
  try:cp.MiniMaxH3SegmentCheckpointSave.execute(latent,images,images,audio,plan,1,run,key,tmp)
  except ValueError:pass
  else:raise AssertionError('overwrite accepted')
 print('Plus AV checkpoint + playable MP4 + resume graph + safety guards: PASS')

if __name__=='__main__':main()
