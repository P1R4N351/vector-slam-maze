"""Deterministic pinhole test room with textured surfaces at known distances."""
import math
import cv2
import numpy as np
from .panorama import camera_axes


class Room:
    name = 'synthetic-room'
    def __init__(self):
        self.x = self.y = self.yaw = 0.
        rng = np.random.default_rng(30)
        self.textures = []
        for wall in range(6):
            tex = cv2.resize(rng.integers(32,220,(96,96,3),dtype=np.uint8),
                             (768,768),interpolation=cv2.INTER_CUBIC)
            for j in range(12):
                cv2.putText(tex,f'{wall}.{j}',(35+(j%3)*220,80+(j//3)*180),
                            cv2.FONT_HERSHEY_SIMPLEX,1.8,(245,245,245),4)
            self.textures.append(tex)

    def pose(self):
        return self.x,self.y,self.yaw,0

    def turn(self, angle):
        self.yaw += angle

    def drive(self, distance):
        self.x += distance*math.cos(math.radians(self.yaw))
        self.y += distance*math.sin(math.radians(self.yaw))

    def capture(self):
        u,v = np.meshgrid(np.arange(320),np.arange(180))
        rays = np.stack(((u-159.5)/185,(v-89.5)/185,np.ones_like(u)),axis=-1)
        rays = rays@camera_axes(self.yaw,0).T
        origin = np.array([self.x,self.y,55.])
        near = np.array([-950,-720,0])
        far = np.array([950,720,500])
        with np.errstate(divide='ignore'):
            t = (np.where(rays>0,far,near)-origin)/rays
        axis = np.argmin(t,axis=2)
        pos = origin + rays*t.min(axis=2)[:,:,None]
        image = np.zeros((180,320,3),np.uint8)
        for k in range(3):
            i,j = (k+1)%3,(k+2)%3
            u = ((pos[:,:,i]-near[i])/(far[i]-near[i])*767).astype('f')
            v = ((pos[:,:,j]-near[j])/(far[j]-near[j])*767).astype('f')
            for side in range(2):
                mask = (axis==k)&((rays[:,:,k]>0)==side)
                sample = cv2.remap(self.textures[2*k+side],u,v,cv2.INTER_LINEAR)
                image[mask] = sample[mask]
        return image,[185.,185.,159.5,89.5],0.,[0,0,55]
