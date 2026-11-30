"""Stop-and-look surveys. Bearings are CCW from the initial heading; lengths are mm."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np


def wrap(deg):
    return (deg + 180) % 360 - 180


def camera_axes(yaw, pitch):
    """World columns for image right, image down and optical forward."""
    a, b = np.radians([yaw, pitch])
    forward = np.array([np.cos(a), np.sin(a), 0])
    up = np.array([0, 0, 1])
    return np.column_stack(([np.sin(a), -np.cos(a), 0],
                            np.sin(b)*forward - np.cos(b)*up,
                            np.cos(b)*forward + np.sin(b)*up))


def stitch(frames, out):
    width, height = 1800, 400
    lon, lat = np.meshgrid(np.linspace(np.pi, -np.pi, width, endpoint=False),
                           np.radians(np.linspace(40, -40, height)))
    rays = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
    total = np.zeros((height, width, 3))
    weights = np.zeros((height, width))
    for f in frames:
        img = cv2.imread(str(out/f['file']))
        fx, fy, cx, cy = f['intrinsics']
        local = rays @ np.array(f['axes'])
        depth = local[:,:,2]
        u = cx + fx*local[:,:,0]/np.maximum(depth, 1e-6)
        v = cy + fy*local[:,:,1]/np.maximum(depth, 1e-6)
        margin = np.minimum.reduce([u, v, img.shape[1]-1-u, img.shape[0]-1-v])
        weight = np.where(depth > 0, np.clip(margin/16, 0, 1)*depth**4, 0)
        sampled = cv2.remap(img, u.astype('f'), v.astype('f'), cv2.INTER_LINEAR)
        total += sampled*weight[:,:,None]
        weights += weight
    image = (total/np.maximum(weights[:,:,None], 1e-12)).astype('uint8')
    name = 'station-%02d.png' % frames[0]['station']
    if not cv2.imwrite(str(out/name), image):
        raise IOError(name)
    return float(np.mean(weights[height//2] > 0))


def reconstruct(first, second, out):
    """Triangulate original-image features using measured poses in millimetres."""
    sift = cv2.SIFT_create(nfeatures=500)
    def features(f):
        img = cv2.imread(str(out/f['file']))
        kp, desc = sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        fx, fy, cx, cy = f['intrinsics']
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]])
        rot = np.array(f['axes']).T
        center = np.array(f['center_mm'])
        proj = K @ np.column_stack((rot, -rot@center))
        return img, kp, desc, proj, center
    points = []
    targets = [features(f) for f in second]
    for f in first:
        img, kp, desc, p, c = features(f)
        if desc is None or len(desc) < 2:
            continue
        for g, (_, kq, dq, q, d) in zip(second, targets):
            if abs(wrap(f['yaw_deg']-g['yaw_deg'])) > 55 or dq is None or len(dq)<2:
                continue
            matcher = cv2.BFMatcher()
            pairs = matcher.knnMatch(desc, dq, k=2)
            reverse = {m.queryIdx:m.trainIdx for m in matcher.match(dq, desc)}
            good = [m for m,n in pairs if m.distance < .72*n.distance and reverse[m.trainIdx]==m.queryIdx]
            if not good:
                continue
            a = np.float64([kp[m.queryIdx].pt for m in good]).T
            b = np.float64([kq[m.trainIdx].pt for m in good]).T
            xyz = cv2.triangulatePoints(p,q,a,b)
            for i, h in enumerate(xyz.T):
                if abs(h[3]) < 1e-9:
                    continue
                h = h/h[3]
                l, r = p@h, q@h
                if min(l[2], r[2]) <= 0:
                    continue
                if max(np.linalg.norm(l[:2]/l[2]-a[:,i]), np.linalg.norm(r[:2]/r[2]-b[:,i])) > 1.5:
                    continue
                v, w = h[:3]-c, h[:3]-d
                if np.dot(v,w)/(np.linalg.norm(v)*np.linalg.norm(w)) > math.cos(math.radians(2)):
                    continue
                x,y = np.rint(a[:,i]).astype(int)
                points.append((*h[:3], *img[y,x,::-1]))
    with (out/'landmarks.ply').open('w') as file:
        file.write(f'ply\nformat ascii 1.0\ncomment units millimetres\nelement vertex {len(points)}\n')
        file.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for point in points:
            file.write('%.3f %.3f %.3f %d %d %d\n' % point)
    # Robust bounds keep isolated distant mismatches from hiding the survey.
    stations = np.array([first[0]['chassis_xy_mm'], second[0]['chassis_xy_mm']])
    xy = np.array([pt[:2] for pt in points]).reshape(-1,2)
    bounds = np.vstack([stations, np.percentile(xy,[1,99],axis=0)]) if len(xy) else stations
    lo, hi = bounds.min(axis=0), bounds.max(axis=0)
    scale = 600/max(1,max(hi-lo))
    def pixel(pos):
        x,y = (pos-lo)*scale
        return int(30+x),int(640-y)
    chart = np.full((690,680,3),245,np.uint8)
    for pos in xy:
        if ((lo<=pos)&(pos<=hi)).all():
            cv2.circle(chart,pixel(pos),1,(125,85,55),-1)
    cv2.line(chart,pixel(stations[0]),pixel(stations[1]),(20,100,210),2)
    for i,pos in enumerate(stations):
        x,y = pixel(pos)
        cv2.circle(chart,(x,y),5,(20,100,210),-1)
        cv2.putText(chart,str(i),(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
    cv2.putText(chart,'Top view | odometry X right, Y up | %.1f mm/px' % (1/scale),
                (16,678),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1)
    if not cv2.imwrite(str(out/'map.png'),chart):
        raise IOError('map.png')
    return len(points)


def survey(bot, out, steps, move, bearing):
    out.mkdir(parents=True, exist_ok=False)
    start = bot.pose()
    frames = []
    report = dict(backend=bot.name, move_mm=move, bearing_deg=bearing, frames=frames,
                  horizon_coverage=[], complete=False)
    def persist():
        tmp = out/'manifest.tmp'
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(out/'manifest.json')
    def pose():
        x,y,yaw,origin = bot.pose()
        if origin != start[3] or not np.isfinite([x,y,yaw]).all():
            raise RuntimeError('Odometry frame changed or became invalid')
        return x,y,yaw
    def face(target):
        error = wrap(target-pose()[2])
        if abs(error)>2:
            bot.turn(error)
        if abs(wrap(target-pose()[2]))>5:
            raise RuntimeError('Measured heading missed target')
    try:
        for station in range(2 if move else 1):
            if station:
                face(start[2]+bearing)
                before = np.array(pose()[:2])
                bot.drive(move)
                delta = np.array(pose()[:2])-before
                angle = math.radians(start[2]+bearing)
                expected = move*np.array([math.cos(angle), math.sin(angle)])
                report['measured_move_xy_mm'] = delta.tolist()
                if np.linalg.norm(delta-expected)>max(8,.12*move):
                    raise RuntimeError('Measured translation missed target')
            for j in range(steps):
                face(start[2]+360*j/steps)
                img, intr, pitch, offset = bot.capture()
                x,y,yaw = pose()
                a = math.radians(yaw)
                dx,dy,z = offset
                center = [x+dx*math.cos(a)-dy*math.sin(a),y+dx*math.sin(a)+dy*math.cos(a),z]
                name = f's{station:02d}-{j:02d}.png'
                if not cv2.imwrite(str(out/name), img):
                    raise IOError(name)
                frames.append(dict(file=name, station=station, yaw_deg=yaw, pitch_deg=pitch,
                                   chassis_xy_mm=[x,y], origin_id=start[3], center_mm=center,
                                   axes=camera_axes(yaw,pitch).tolist(), intrinsics=intr, time_s=time.time()))
                persist()
            face(start[2])
            ring = frames[-steps:]
            coverage = stitch(ring,out)
            report['horizon_coverage'].append(coverage)
            if coverage < .995:
                raise RuntimeError('Panorama has missing horizon sectors')
            if station:
                report['landmarks'] = reconstruct(frames[:steps],ring,out)
        report['complete'] = True
    finally:
        persist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend',choices=['fixture','vector','cozmo'])
    parser.add_argument('out',type=Path)
    parser.add_argument('--views',type=int,default=18,choices=range(12,37))
    parser.add_argument('--move-mm',type=float,default=0)
    parser.add_argument('--bearing-deg',type=float,default=0)
    parser.add_argument('--serial')
    parser.add_argument('--camera', type=Path, help='Calibrated hardware camera JSON')
    args = parser.parse_args()
    if not 0<=args.move_mm<=600 or not math.isfinite(args.bearing_deg):
        parser.error('Use a finite bearing and 0 to 600 mm')
    def run(bot):
        result = survey(bot,args.out,args.views,args.move_mm,args.bearing_deg)
        print({k:v for k,v in result.items() if k!='frames'})
    if args.backend=='fixture':
        from .panorama_fixture import Room
        run(Room())
    else:
        from .panorama_robot import connect
        if args.backend=='vector' and not args.serial:
            parser.error('Select the Vector by serial')
        connect(args,run)


if __name__=='__main__':
    main()
