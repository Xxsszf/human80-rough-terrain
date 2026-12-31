import os
from pathlib import Path
import mujoco as mj
from importlib.util import find_spec
def locate(var, pkg, suffix):
    if os.getenv(var):return Path(os.environ[var]).resolve()
    spec=find_spec(pkg)
    if spec is None:raise FileNotFoundError(f'Please set {var} or install {pkg}')
    return Path(next(iter(spec.submodule_search_locations)))/suffix
lib=locate('MYO_SIM_MODELS','myo_sim','models')
xmlfile=locate('MYOSUITE_LEG_XML','myosuite','envs/myo/assets/leg/myolegs_with_torso.xml')
def build(objects=''):
    s=xmlfile.read_text(encoding='utf8')
    s=s.replace('../myo_sim/torso/', (lib/'legacy/torso').as_posix()+'/').replace('../myo_sim/',lib.as_posix()+'/')
    s='\n'.join(x for x in s.splitlines() if 'myosuite_scene.xml' not in x and 'name="terrain"' not in x)
    s=s.replace('<compiler meshdir=', '<option timestep="0.001"/><size memory="6M"/><compiler meshdir=').replace('<worldbody>','<worldbody>'+objects)
    s=s.replace('meshdir=\''+lib.as_posix()+'/',"meshdir='"+lib.as_posix()+'/')
    s=s.replace('<include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/>','<frame euler="0 0 1.57"><include file="'+(lib/'legacy/torso/assets/myotorso_rigid_chain.xml').as_posix()+'"/></frame>')
    return mj.MjModel.from_xml_string(s,assets={'torso_lowpoly-v1.stl':(lib/'meshes/torso_lowpoly-v1.stl').read_bytes()})
