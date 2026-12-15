"""Generate the simulation assets without modifying the CAD export."""
from pathlib import Path
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
# Simulation hypothesis, not a measured tendon transmission.
FOLLOWERS = {'th_ip_joint': ('th_mcp_joint', 0.75)}
FINGERS = ('ff', 'mf', 'rf', 'lf')
FOLLOWERS.update({f'{f}_dip_joint': (f'{f}_mcp_joint', 0.8) for f in FINGERS})
TCP_IN_PALM = (0.008, -0.07, 0.045)


def vec(values):
    return ' '.join(f'{v:.12g}' for v in values)


def build():
    source = ET.parse(ROOT / 'M6 R-rudf.urdf')
    for mesh in source.iter('mesh'):
        mesh.set('filename', Path(mesh.get('filename')).name)
    for j in source.iter('joint'):
        limit = j.find('limit')
        lo, hi = sorted(float(limit.get(k)) for k in ('lower', 'upper'))
        limit.attrib.update(lower=str(lo), upper=str(hi))
        # Positive flexion should curl the fingertips towards the palm.
        if j.get('name') == 'th_mcp_joint' or j.get('name').endswith('_dip_joint'):
            axis = j.find('axis')
            axis.set('xyz', vec(-float(x) for x in axis.get('xyz').split()))
    source.write(ROOT / 'm6.urdf', encoding='utf-8')

    model = ET.Element('mujoco', model='CasiaHand M6 right')
    add = ET.SubElement
    add(model, 'compiler', angle='radian', meshdir='../assets', autolimits='true')
    add(model, 'option', integrator='implicitfast', cone='elliptic', impratio='10')
    assets = add(model, 'asset')
    world = add(model, 'worldbody')
    tcp = add(world, 'body', name='tcp')
    add(tcp, 'freejoint')
    add(world, 'body', name='mocap', mocap='true')
    constraints = add(model, 'equality')
    add(constraints, 'weld', body1='mocap', body2='tcp', solref='.01 1')
    motors = add(model, 'actuator')
    # The fixed palm is part of the free TCP body. Palm -Y becomes TCP +Z.
    rot = Rotation.from_euler('x', -90, degrees=True)
    palm = add(tcp, 'body', name='palm_link', pos=vec(-rot.apply(TCP_IN_PALM)),
               quat=vec(rot.as_quat()[[3, 0, 1, 2]]))
    bodies = {'palm_link': palm}
    for j in source.iter('joint'):
        name = j.get('name')
        child = j.find('child').get('link')
        origin = j.find('origin')
        r = Rotation.from_euler('xyz', list(map(float, origin.get('rpy').split())))
        body = add(bodies[j.find('parent').get('link')], 'body', name=child,
                   pos=origin.get('xyz'), quat=vec(r.as_quat()[[3, 0, 1, 2]]))
        bodies[child] = body
        limits = '0 ' + j.find('limit').get('upper')
        add(body, 'joint', name=name, axis=j.find('axis').get('xyz'), range=limits,
            damping='.04', armature='.0001')
        if name in FOLLOWERS:
            driver, ratio = FOLLOWERS[name]
            add(constraints, 'joint', joint1=name, joint2=driver,
                polycoef=f'0 {ratio} 0 0 0', solref='.005 1')
        else:
            # Filter abrupt policy commands during the 400 ms closing phase.
            add(motors, 'position', name=name+'_ctrl', joint=name, kp='3', timeconst='0.075',
                ctrlrange=limits, forcerange='-.6 .6')
    for link in source.iter('link'):
        name = link.get('name')
        body = bodies[name]
        inertia = link.find('inertial/inertia')
        add(body, 'inertial', pos=link.find('inertial/origin').get('xyz'),
            mass=link.find('inertial/mass').get('value'),
            fullinertia=' '.join(inertia.get(i) for i in 'ixx iyy izz ixy ixz iyz'.split()))
        filename = link.find('collision/geometry/mesh').get('filename')
        add(assets, 'mesh', name=name, file='../CasiahandM6/'+filename)
        # Give the hand's faster response more weight than the object defaults.
        # No extra object margin: grasp evaluation requires physical contact.
        add(body, 'geom', name=name, type='mesh', mesh=name, friction='1 .005 .0001',
            solmix='100', solref='0.004 1', solimp='0.90 0.99 0.001')

    # The stock 20 ms contact response lets the driven thumb cross a fingertip.
    # Use a small advance margin only for these self-contacts.
    contact = add(model, 'contact')
    opposing = ['palm_link'] + [f'{f}_{part}_link' for f in FINGERS
                                for part in ('proximal', 'distal')]
    for thumb in ('th_proximal_link', 'th_distal_link'):
        for other in opposing:
            add(contact, 'pair', geom1=thumb, geom2=other, margin='0.0008',
                solref='0.004 0.6', solimp='0.99 0.999 0.0005')

    ET.indent(model)
    ET.ElementTree(model).write(ROOT / 'hand.xml', encoding='utf-8')


if __name__ == '__main__':
    build()
