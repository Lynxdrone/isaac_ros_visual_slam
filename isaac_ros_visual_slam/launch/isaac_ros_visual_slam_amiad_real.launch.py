# SPDX-License-Identifier: Apache-2.0
"""cuVSLAM with 1 to 4 ZED X stereo pairs of the real AMIAD rig, SVGA or HD1080 (one launch for the
isaac_ros_visual_slam_amiad_{2,4,6,8}cam_{svga,1080p}_real.launch.py variants;
Isaac Sim versions: isaac_ros_visual_slam_isaac_sim_amiad_{2,4,6,8}cam.launch.py).

    ros2 launch amiad_nav onboard.launch.py        # ZED X, Epson IMU (/imu/data), rover URDF
    ros2 launch isaac_ros_visual_slam isaac_ros_visual_slam_amiad_real.launch.py \\
        resolution:=1080p num_cameras:=8 [imu:=true]

Arguments:
    resolution   svga (ZED SVGA 960x600) | 1080p (ZED HD1080 1920x1080), default 1080p: selects the
                 Kalibr calibration set; must match the ZED wrapper grab_resolution (intrinsics come
                 from its camera_info).
    num_cameras  2 | 4 | 6 | 8 (2 images per ZED), default 2:
                 2: front   4: + rear   6: + left   8: + right
    cameras      any set of ZED, comma separated, overrides num_cameras, e.g. cameras:=left,right
                 or cameras:=rear,left,right (sorted front, rear, left, right, blackfly; default '': num_cameras)
                 blackfly: FLIR Blackfly S pair, rectified by amiad_nav blackfly_rectify.py (onboard.launch.py, or
                 blackfly_rectify.launch.py for a bag replay), stamps in IMU time; alone or with any ZED
                 (cameras:=blackfly, cameras:=front,blackfly), always the last pair

Camera extrinsics: one Epson IMU (imu_link) and, per resolution, the Kalibr camera-IMU calibration of each
ZED X (<arm>_cameras_imu[_1080p].bag_0-camchain-imucam.yaml, same values as basalt_ros
config/<resolution>/zedx_*_calib_zed_real.json): static TFs imu_link -> zed_<arm>_{left,right}_camera_optical_frame_epson.
Separate frame names, so they do not clash with the CAD optical frames of the rover URDF; base_link -> imu_link
comes from that URDF (rover_description rover_amiad.urdf.xacro, started by amiad_nav onboard.launch.py,
or robot_description:=true).

Inputs (camera index -> topic, optical frame):
    0,1 front  2,3 rear  4,5 left  6,7 right   (left, right of each ZED; pairs = stereo), then blackfly
    /zed_<arm>/zed_node/<eye>/gray/rect/image, /zed_<arm>/zed_node/<eye>/gray/rect/camera_info
    zed_<arm>_<eye>_camera_optical_frame_epson
    blackfly: /stereo/blackfly_<eye>/rect/image, /stereo/blackfly_<eye>/rect/camera_info,
    blackfly_<eye>_camera_optical_frame_epson
    imu:=true: /imu/data (frame imu_link), cuVSLAM VIO mode

Calibration sets (calibration:=, amiad_nav/launch/vio_calibrations.py, default epson = everything above):
epson_raw (Epson IMU) and sbg_raw (SBG PULSE-40, /sbg/imu/data, frame sbg_imu_link), Kalibr on the RAW images, SVGA
only: camera poses amiad_nav/config/isaac/camera_poses_<set>.yaml in the IMU frame of the set, IMU noise
imu_<imu>.yaml, images rectified by amiad_nav blackfly_rectify.py (onboard.launch.py calibration:=<set>, or
rectify_raw.launch.py for a bag replay) on /zed_<arm>/zed_node/<eye>/gray/rect_<set>/{image,camera_info} and
/stereo/blackfly_<eye>/rect_<set>/{image,camera_info}, optical frames <...>_camera_optical_frame_<set>.
imu_topic, imu_rate and frame_suffix default to the values of the set.
    ros2 launch isaac_ros_visual_slam isaac_ros_visual_slam_amiad_real.launch.py resolution:=svga num_cameras:=8 \
        calibration:=sbg_raw imu:=true

Tuning (tuning:=true, default): the official setting of the ZED set, amiad_nav/config/vio_tuning.yaml (cuvslam:
<set>: imu, VIO or VO when imu:= is not given; imu_noise_scale, x the Kalibr noise of imu_epson.yaml; parameters,
node parameters), generated from the evaluation (amiad_analyze_vio/tune_kalibr1207.py official). overrides:= is
applied on top. tuning:=false: the launch values (VO unless imu:=true, Kalibr noise x1).
Outputs: map -> odom -> base_link TF (publish_tf:=false to disable), /visual_slam/tracking/odometry, ...

Comparison with FAST-LIVO2 (output_frame:=livox_frame [odom_frame:=camera_init]):
    cuVSLAM tracks the URDF livox_frame (Livox Mid-360, child of base_link through the rig URDF) instead of
    base_link: the rig extrinsics are taken from TF livox_frame -> camera optical frames / imu_link, so the
    odometry is the pose of livox_frame in an odom frame that starts on livox_frame (identity at the first
    tracked image), the convention of FAST-LIVO2 (world = first lidar pose). /visual_slam/tracking/odometry
    then has child_frame_id livox_frame and is directly comparable with /lio_odom (evo / ov_eval).
    The odom -> livox_frame TF is never broadcast (livox_frame already has its URDF parent); map -> odom
    is still published with publish_tf:=true.

    align_frame:=livox_frame: instead of starting at identity, the odometry (and the SLAM pose) starts
    on the TF pose odom_frame -> livox_frame at the first tracked image, e.g. the FAST-LIVO2 pose with
    odom_frame:=camera_init when FAST-LIVO2 publishes camera_init -> ... -> livox_frame on TF. Same
    physical frame as output_frame, so the two trajectories share their start. cuVSLAM publishes nothing
    until that TF exists ("Waiting for TF ... to align the odometry").
"""

import os
import sys

import launch
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode

IMU_FRAME = 'imu_link'   # Epson IMU frame (calibration set epson; others: vio_calibrations imu_frame)

# Stereo pairs in camera index order; num_cameras takes the first num_cameras / 2.
# Order matters: cuVSLAM treats cameras (0,1), (2,3), ... as stereo pairs.
ARMS = ['front', 'rear', 'left', 'right']
NUM_CAMERAS = ['2', '4', '6', '8']
# every stereo pair of a set (cameras:=): the ZED, then the rectified FLIR Blackfly S pair
CAMERAS = ARMS + ['blackfly']

# Calibration (amiad_nav/config/isaac/): camera_poses.yaml, T_imu_cam per resolution and camera:
# (x, y, z, qx, qy, qz, qw) of the camera optical frame in the Epson IMU frame (x forward, y left, z up),
# generated by amiad_nav/scripts/tools/gen_isaac_camera_poses.py from basalt_ros (the same calibration as
# Basalt and OKVIS2-X, the 2 cameras of a ZED with the same rotation as cuVSLAM rectified_images requires;
# see the file header); imu_epson.yaml, Epson G366 noise model.


def amiad_config_dir():
    """amiad_nav/config/isaac: installed share directory, else the source tree next to this package"""
    try:
        return os.path.join(get_package_share_directory('amiad_nav'), 'config', 'isaac')
    except Exception:  # amiad_nav not installed in this environment
        here = os.path.dirname(os.path.realpath(__file__))
        return os.path.normpath(os.path.join(here, '..', '..', '..', 'amiad_nav', 'config', 'isaac'))


# calibration sets (amiad_nav/launch/vio_calibrations.py, shared with Basalt, OKVIS2-X and the generators)
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(amiad_config_dir())), 'launch'))
import vio_calibrations  # noqa: E402


def load_calibration(calibration=vio_calibrations.DEFAULT_CALIBRATION):
    import yaml
    d = amiad_config_dir()
    cal = vio_calibrations.calibration(calibration)
    # AMIAD_ISAAC_CAMERA_POSES: another camera_poses.yaml (offline evaluation of an older calibration)
    with open(os.environ.get('AMIAD_ISAAC_CAMERA_POSES')
              or os.path.join(d, f"camera_poses{cal['suffix']}.yaml")) as f:
        poses = yaml.safe_load(f)
    with open(os.path.join(d, cal['imu_noise'])) as f:
        imu = yaml.safe_load(f)
    return ({res: {(arm, eye): tuple(float(x) for x in v)
                   for arm, eyes in arms.items() for eye, v in eyes.items()} for res, arms in poses.items()},
            {k: float(v) for k, v in imu.items()})


CAMERA_POSES, IMU_NOISE = load_calibration()


def load_tuning(arms):
    """official setting of the ZED set (amiad_nav/config/vio_tuning.yaml, cuvslam part), {} if none"""
    import yaml
    path = os.path.join(os.path.dirname(amiad_config_dir()), 'vio_tuning.yaml')
    if not os.path.isfile(path):
        return {}, path
    name = 'all' if list(arms) == ARMS else '_'.join(arms)
    with open(path) as f:
        return (yaml.safe_load(f) or {}).get('cuvslam', {}).get(name, {}), path

def image_topics(arm, eye, calibration=vio_calibrations.DEFAULT_CALIBRATION):
    """(image, camera_info) of a camera: /zed_<arm>/zed_node/<eye>/gray/rect<_set>/..., /stereo/blackfly_<eye>/..."""
    return (vio_calibrations.image_topic(calibration, arm, eye, 'image'),
            vio_calibrations.image_topic(calibration, arm, eye, 'camera_info'))

# sync_matching_threshold_ms when sync_ms is empty: the 2 images of one ZED share a stamp, several ZED
# streams are stamped independently
SYNC_MS_ONE_ZED = 5.0
SYNC_MS_MULTI_ZED = 20.0


def parse_overrides(text, parameters):
    """'name=value;name=value' -> {name: value} (YAML-typed); an int given for a float parameter of
    `parameters` becomes a float (ROS 2 rejects an int for a double parameter)."""
    import yaml
    out = {}
    for item in [i.strip() for i in text.replace(',', ';').split(';') if i.strip()]:
        if '=' not in item:
            raise RuntimeError(f"overrides: expected name=value, got '{item}'")
        name, value = (x.strip() for x in item.split('=', 1))
        value = yaml.safe_load(value)
        if isinstance(parameters.get(name), float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        out[name] = value
    return out


def optical_frame(arm, eye, suffix='_epson'):
    return f'{arm if arm == "blackfly" else "zed_" + arm}_{eye}_camera_optical_frame{suffix}'


def launch_setup(context):
    calibration = LaunchConfiguration('calibration').perform(context).strip() or vio_calibrations.DEFAULT_CALIBRATION
    cal = vio_calibrations.calibration(calibration)
    camera_poses, imu_noise = load_calibration(calibration)
    imu_frame = cal['imu_frame']
    resolution = LaunchConfiguration('resolution').perform(context).strip().lower()
    if resolution not in camera_poses:
        raise RuntimeError(f"calibration {calibration}: resolution must be one of {list(camera_poses)}, "
                           f"got '{resolution}'")
    camera_arg = LaunchConfiguration('cameras').perform(context).strip()
    if camera_arg:
        names = {a.strip() for a in camera_arg.split(',') if a.strip()}
        if not names or names - set(CAMERAS):
            raise RuntimeError(f"cameras must be a comma separated list of {CAMERAS}, got '{camera_arg}'")
        arms = [a for a in CAMERAS if a in names]
        num_cameras = str(2 * len(arms))
    else:
        num_cameras = LaunchConfiguration('num_cameras').perform(context).strip()
        if num_cameras not in NUM_CAMERAS:
            raise RuntimeError(f"num_cameras must be one of {NUM_CAMERAS}, got '{num_cameras}'")
        arms = ARMS[:int(num_cameras) // 2]
    poses = camera_poses[resolution]
    cameras = [(arm, eye) for arm in arms for eye in ('left', 'right')]

    tuning, tuning_path = load_tuning(arms) \
        if LaunchConfiguration('tuning').perform(context).lower() == 'true' else ({}, '')
    imu_arg = LaunchConfiguration('imu').perform(context).strip().lower()
    use_imu = imu_arg == 'true' if imu_arg in ('true', 'false') else bool(tuning.get('imu', False))
    # optical frame names zed_<arm>_<eye>_camera_optical_frame<suffix>: a bag recorded while this
    # launch ran has these static TFs in /tf_static (calibration of that time); a replay with the
    # same names mixes them with the current CAMERA_POSES (cuVSLAM: "Rectified stereo camera mode
    # requires rectified stereo cameras"), so replays use another suffix
    suffix = LaunchConfiguration('frame_suffix').perform(context).strip() or cal['optical_frame_suffix']
    imu_topic = LaunchConfiguration('imu_topic').perform(context).strip() or cal['imu_topic']
    imu_rate = float(LaunchConfiguration('imu_rate').perform(context).strip() or cal['imu_rate'])
    publish_tf = LaunchConfiguration('publish_tf').perform(context).lower() == 'true'
    sync_ms = LaunchConfiguration('sync_ms').perform(context).strip()
    sync_ms = float(sync_ms) if sync_ms else (SYNC_MS_ONE_ZED if len(arms) == 1 else SYNC_MS_MULTI_ZED)
    output_frame = LaunchConfiguration('output_frame').perform(context).strip() or 'base_link'
    odom_frame = LaunchConfiguration('odom_frame').perform(context).strip() or 'odom'
    # a frame of the URDF other than base_link (e.g. livox_frame) already has a parent: cuVSLAM must not
    # broadcast odom -> <output_frame> on TF, the pose only goes to the odometry topics
    publish_odom_tf = publish_tf and output_frame == 'base_link'
    align_frame = LaunchConfiguration('align_frame').perform(context).strip()
    if align_frame and publish_odom_tf:
        # odom -> align_frame would go through cuVSLAM's own odom -> base_link TF, which it only
        # publishes once aligned: it would wait forever
        raise RuntimeError(f'align_frame:={align_frame} needs the TF {odom_frame} -> {align_frame} from '
                           f'another estimator: use publish_tf:=false or output_frame:=livox_frame')

    actions = [LogInfo(msg=f'[visual_slam] calibration set {calibration} ({cal["description"]}), '
                           f'{resolution}, {num_cameras} cameras ({", ".join(arms)}), '
                           f'sync {sync_ms} ms, {"VIO" if use_imu else "multi camera"}, '
                           f'pose of {output_frame} in {odom_frame}'
                           + ('' if publish_odom_tf or not publish_tf else
                              f' (no TF {odom_frame} -> {output_frame}: frame of the URDF)')
                           + (f', start aligned on TF {odom_frame} -> {align_frame}' if align_frame else ''))]

    actions += [
        Node(package='tf2_ros', executable='static_transform_publisher',
             name=f'{calibration}_{imu_frame}_to_zed_{arm}_{eye}',
             arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                        '--qx', str(qx), '--qy', str(qy), '--qz', str(qz), '--qw', str(qw),
                        '--frame-id', imu_frame, '--child-frame-id', optical_frame(arm, eye, suffix)])
        for arm, eye in cameras
        for x, y, z, qx, qy, qz, qw in [poses[(arm, eye)]]]

    remappings = []
    for idx, (arm, eye) in enumerate(cameras):
        image, info = image_topics(arm, eye, calibration)
        remappings += [(f'visual_slam/image_{idx}', image),
                       (f'visual_slam/camera_info_{idx}', info)]
    parameters = {
        # true when replaying a bag with ros2 bag play --clock
        'use_sim_time': LaunchConfiguration('use_sim_time').perform(context).lower() == 'true',
        'tracking_mode': 1 if use_imu else 0,  # 1: VIO (IMU fusion), 0: multi camera
        'num_cameras': len(cameras),
        'min_num_images': len(cameras),
        'camera_optical_frames': [optical_frame(arm, eye, suffix) for arm, eye in cameras],
        # rig frame of cuVSLAM: base_link, or livox_frame to compare with FAST-LIVO2 (see output_frame)
        'base_frame': output_frame,
        'odom_frame': odom_frame,
        'map_frame': 'map',
        # '': odometry starts at identity; else starts on the TF pose odom_frame -> align_frame
        'align_frame': align_frame,
        # false: odometry topics only, e.g. when basalt owns odom/base_link on TF
        'publish_odom_to_base_tf': publish_odom_tf,
        'publish_map_to_odom_tf': publish_tf,
        'rectified_images': True,
        'enable_image_denoising': True,
        'sync_matching_threshold_ms': sync_ms,
        'image_jitter_threshold_ms': float(LaunchConfiguration('jitter_ms').perform(context)),
        'enable_slam_visualization': True,
        'enable_observations_view': True,
        'enable_landmarks_view': True,
    }
    if use_imu:
        remappings.append(('visual_slam/imu', imu_topic))
        parameters.update({
            'imu_frame': imu_frame,
            # noise model of the IMU of the set, amiad_nav/config/isaac/imu_<imu>.yaml, x the tuned scale
            **{k: v if k == 'calibration_frequency' else v * float(tuning.get('imu_noise_scale', 1))
               for k, v in imu_noise.items()},
            'imu_jitter_threshold_ms': 2000.0 / imu_rate,
        })

    if tuning:
        parameters.update(tuning.get('parameters', {}))
        actions.append(LogInfo(msg=f"[cuVSLAM] tuning {tuning.get('label')} of {'_'.join(arms)} (max drift "
                                   f"{tuning.get('drift_max')} %, {tuning_path}): {'VIO' if use_imu else 'VO'}"
                                   + (f", IMU noise x{tuning.get('imu_noise_scale', 1)}" if use_imu else '')
                                   + f", {tuning.get('parameters', {})}"))
    elif tuning_path:
        actions.append(LogInfo(msg=f"[cuVSLAM] no tuning for {'_'.join(arms)} in {tuning_path}"))

    # overrides: cuVSLAM parameters replacing the ones above (parameter sweeps, record_bag.sh -p)
    overrides = LaunchConfiguration('overrides').perform(context).strip().strip('\'"')
    if overrides and overrides.lower() != 'none':
        changes = parse_overrides(overrides, parameters)
        parameters.update(changes)
        actions.append(LogInfo(msg=f'[cuVSLAM] overrides {changes}'))

    visual_slam_node = ComposableNode(
        name='visual_slam_node',
        package='isaac_ros_visual_slam',
        plugin='nvidia::isaac_ros::visual_slam::VisualSlamNode',
        remappings=remappings,
        parameters=[parameters])

    actions.append(ComposableNodeContainer(
        name='visual_slam_launch_container',
        namespace='',
        package='rclcpp_components',
        executable='component_container_mt',
        composable_node_descriptions=[visual_slam_node],
        output='screen',
    ))
    return actions


def generate_launch_description():

    # base_link -> imu_link (and the rig frames); onboard.launch.py already runs it
    robot_description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('rover_description'), 'launch', 'state_publisher.launch.py')),
        launch_arguments={'model': os.path.join(get_package_share_directory('rover_description'),
                                                'urdf', 'rover_amiad.urdf.xacro'),
                          'jsp': 'false', 'use_sim_time': 'false'}.items(),
        condition=IfCondition(LaunchConfiguration('robot_description')),
    )

    return launch.LaunchDescription([
        DeclareLaunchArgument('resolution', default_value='1080p',
                              description=f'ZED grab resolution {list(CAMERA_POSES)}: selects the '
                                          'Kalibr camera-IMU extrinsics'),
        DeclareLaunchArgument('num_cameras', default_value='2',
                              description='2 (front), 4 (+ rear), 6 (+ left) or 8 (+ right): '
                                          'ZED X images, 2 per stereo pair'),
        DeclareLaunchArgument('cameras', default_value='',
                              description=f'camera set, comma separated among {CAMERAS} (e.g. left,right, '
                                          'blackfly, front,blackfly); '
                                          'overrides num_cameras. Empty: num_cameras'),
        DeclareLaunchArgument('robot_description', default_value='false',
                              description='start robot_state_publisher with the rover + AMIAD short rig '
                                          'URDF (true if onboard.launch.py is not running)'),
        DeclareLaunchArgument('publish_tf', default_value='true',
                              description='broadcast map -> odom -> base_link (false when another '
                                          'estimator, e.g. basalt, publishes base_link)'),
        DeclareLaunchArgument('output_frame', default_value='livox_frame',
                              description='frame whose pose cuVSLAM estimates: base_link, or livox_frame '
                                          '(URDF Livox Mid-360) to compare with FAST-LIVO2 /lio_odom; '
                                          'other than base_link: no odom -> output_frame TF'),
        DeclareLaunchArgument('odom_frame', default_value='odom',
                              description='odometry frame name (e.g. camera_init, the FAST-LIVO2 world, '
                                          'with output_frame:=livox_frame)'),
        DeclareLaunchArgument('align_frame', default_value='',
                              description='e.g. livox_frame: start the odometry on the TF pose odom_frame -> '
                                          'align_frame published by another estimator (FAST-LIVO2 with '
                                          'odom_frame:=camera_init); empty: start at identity'),
        DeclareLaunchArgument('imu', default_value='',
                              description='true: VIO mode with the Epson IMU (Kalibr extrinsics), false: VO; '
                                          'empty: the tuned mode of the ZED set (VO without tuning)'),
        DeclareLaunchArgument('tuning', default_value='true',
                              description='true: official setting of the ZED set (amiad_nav/config/vio_tuning.yaml);'
                                          ' false: the launch values'),
        DeclareLaunchArgument('calibration', default_value=vio_calibrations.DEFAULT_CALIBRATION,
                              description=f'calibration set {list(vio_calibrations.CALIBRATIONS)}: epson (Epson IMU, '
                                          'ZED SDK rectified images), epson_raw / sbg_raw (Epson / SBG IMU, raw images '
                                          'rectified by amiad_nav blackfly_rectify.py, svga only)'),
        DeclareLaunchArgument('imu_topic', default_value='',
                              description='IMU topic (imu:=true); empty: the one of the calibration set '
                                          '(/imu/data Epson, /sbg/imu/data SBG)'),
        DeclareLaunchArgument('imu_rate', default_value='',
                              description='IMU output rate [Hz], for the IMU jitter check; empty: the one of the '
                                          'calibration set (Epson 400 Hz, onboard.launch.py imu_dout_rate 8; SBG 500 Hz)'),
        DeclareLaunchArgument('sync_ms', default_value='',
                              description='max stamp difference [ms] between the images of one frame '
                                          f'(empty: {SYNC_MS_ONE_ZED} for 1 ZED, {SYNC_MS_MULTI_ZED} for several)'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='true: /clock time, to replay a bag (ros2 bag play --clock)'),       
        DeclareLaunchArgument('frame_suffix', default_value='',
                              description='camera optical frames zed_<arm>_<eye>_camera_optical_frame<suffix>; '
                                          'empty: the one of the calibration set (_epson, _epson_raw, _sbg_raw); '
                                          'bag replays: another one (e.g. _epson_replay), the bag '
                                          '/tf_static already has the _epson ones of the recording'),
        DeclareLaunchArgument('overrides', default_value='',
                              description='cuVSLAM node parameters replacing the launch ones, '
                                          '"name=value;..." e.g. "multicam_mode=2;'
                                          'enable_ground_constraint_in_odometry=true" (none: no change)'),
        DeclareLaunchArgument('jitter_ms', default_value='70.0',
                              description='max delta between frames before a warning '
                                          '(> 1000 / camera rate)'),        
        robot_description,
        OpaqueFunction(function=launch_setup),
    ])
