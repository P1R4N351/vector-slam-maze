"""Original SDK adapters. Start off charger on a level, clear scan area."""
import json
import math
import time

import cv2
import numpy as np

from .sensor_bridge import CameraIntrinsics


class Hardware:
    def __init__(self, robot, kind, calibration):
        self.robot = robot
        self.name = kind
        self.cal = calibration

    def pose(self):
        r = self.robot
        status = r.status if self.name=='vector' else r
        if status.is_on_charger or status.is_picked_up or status.is_cliff_detected:
            raise RuntimeError('Robot on charger, lifted, or reporting a cliff')
        p = r.pose
        if not p or not p.is_valid:
            raise RuntimeError('No valid robot pose')
        return p.position.x,p.position.y,p.rotation.angle_z.degrees,int(p.origin_id)

    def turn(self, angle):
        self.pose()
        if self.name=='vector':
            from .movement_directives import bounded_turn
            result = bounded_turn(self.robot,math.radians(angle),speed_dps=40,strict=True)
            if not result.ok:
                raise RuntimeError(result.detail)
        else:
            from cozmo.util import degrees
            action = self.robot.turn_in_place(degrees(angle),speed=degrees(40))
            action.wait_for_completed()
            if not action.has_succeeded:
                raise RuntimeError(str(action.failure_reason))

    def drive(self, distance):
        self.pose()
        if self.name=='vector':
            from .movement_directives import bounded_drive
            result = bounded_drive(self.robot,distance,speed_mmps=40,strict=True)
            if not result.ok:
                raise RuntimeError(result.detail)
        else:
            from cozmo.util import distance_mm, speed_mmps
            remaining = distance
            while remaining>0:
                self.pose()
                step = min(30,remaining)
                act = self.robot.drive_straight(distance_mm(step),speed_mmps(35),should_play_anim=False)
                act.wait_for_completed()
                if not act.has_succeeded:
                    raise RuntimeError(str(act.failure_reason))
                remaining -= step

    def capture(self):
        time.sleep(.20)
        if self.name=='vector':
            from .sdk_session import poll_latest_camera_image
            current = poll_latest_camera_image(self.robot)
            latest = current.image_id if current else -1
            frame = poll_latest_camera_image(self.robot,min_image_id=latest)
            if frame is None or frame.image_id<=latest:
                raise RuntimeError('Camera stalled')
        else:
            world = self.robot.world
            current = world.latest_image
            number = current.image_number if current else -1
            deadline = time.monotonic()+2
            while time.monotonic()<deadline:
                frame = world.latest_image
                if frame and frame.image_number>number:
                    break
                time.sleep(.04)
            else:
                raise RuntimeError('Camera stalled')
        img = cv2.cvtColor(np.asarray(frame.raw_image.convert('RGB')),cv2.COLOR_RGB2BGR)
        h,w = img.shape[:2]
        pitch = (math.degrees(self.robot.head_angle_rad) if self.name=='vector'
                 else self.robot.head_angle.degrees)
        if self.cal:
            c = self.cal
            if [w,h]!=c['size']:
                raise ValueError('Calibration resolution differs from frame')
            intr = c['intrinsics']
            fx,fy,cx,cy = intr
            K = np.float64([[fx,0,cx],[0,fy,cy],[0,0,1]])
            if c.get('distortion'):
                img = cv2.undistort(img,K,np.float64(c['distortion']))
            return img,intr,pitch+c['pitch_offset_deg'],c['center_mm']
        cfg = getattr(self.robot.camera, 'config', None)
        if not cfg or not cfg.focal_length or not cfg.center:
            raise RuntimeError('Camera intrinsics unavailable; supply --camera')
        if self.name=='cozmo':
            # Factory Cozmo intrinsics refer to its native QVGA image.
            sx,sy = w/320,h/240
            return img,[cfg.focal_length.x*sx,cfg.focal_length.y*sy,
                        cfg.center.x*sx,cfg.center.y*sy],pitch,[0,0,0]
        c = CameraIntrinsics.from_sdk_config(cfg,w,h)
        # Relative-height reconstruction using the chassis pivot as camera origin.
        return img,[c.fx,c.fy,c.cx,c.cy],pitch,[0,0,0]


def connect(args, run):
    cal = json.loads(args.camera.read_text()) if args.camera else None
    if args.backend=='vector':
        from .sdk_session import VectorSDKSession
        with VectorSDKSession(serial=args.serial, active=True, via_vector=True, enable_camera=True) as robot:
            run(Hardware(robot,'vector',cal))
    else:
        import cozmo
        def connected(robot):
            robot.camera.image_stream_enabled = True
            try:
                run(Hardware(robot,'cozmo',cal))
            finally:
                robot.stop_all_motors()
                robot.camera.image_stream_enabled = False
        automatic = cozmo.robot.Robot.drive_off_charger_on_connect
        try:
            cozmo.robot.Robot.drive_off_charger_on_connect = False
            cozmo.run_program(connected)
        finally:
            cozmo.robot.Robot.drive_off_charger_on_connect = automatic
