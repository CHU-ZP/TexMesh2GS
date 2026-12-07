"""Lazy compiled CPU kernels for the experimental textured partition initializer."""
import ctypes as ct
from functools import lru_cache
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np

_SOURCE=Path(__file__).with_name('texture_partition_native.cpp')
_DPTR=ct.POINTER(ct.c_double)
_FPTR=ct.POINTER(ct.c_float)
_IPTR=ct.POINTER(ct.c_int32)
_FLAGS=('-std=c++17','-O3','-fPIC','-shared','-ffp-contract=off')

@lru_cache(maxsize=1)
def library():
    compiler=os.environ.get('CXX','g++')
    cache=Path(os.environ.get('MESH2GS_NATIVE_CACHE_DIR',str(Path(os.environ.get('RUNTIME',Path.home()/'.cache/mesh2gaussian'))/'native')))
    cache.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(_SOURCE.read_bytes()+repr((_FLAGS,compiler,platform.machine())).encode()).hexdigest()[:24]
    so=cache/f'texture_partition-{key}.so';lock=cache/f'{key}.lock'
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not so.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                temp=Path(work)/'native.so'
                subprocess.run([compiler,*_FLAGS,str(_SOURCE),'-o',str(temp)],check=True)
                temp.replace(so)
    l=ct.CDLL(str(so))
    signatures={
        'm2g_clip_halfplane':[_DPTR,ct.c_int,_DPTR,ct.c_double,_DPTR,ct.c_int],
        'm2g_clip_box_areas':[_DPTR,ct.c_int,_DPTR,_DPTR,ct.c_int,_DPTR],
        'm2g_polygon_moments':[_DPTR,ct.c_int,_DPTR],
        'm2g_tile_exact':[_DPTR,ct.c_int,ct.POINTER(_FPTR),_IPTR,_IPTR,ct.c_int,ct.c_int,ct.c_int,_DPTR],
    }
    for name,args in signatures.items():
        f=getattr(l,name);f.argtypes=args;f.restype=ct.c_int
    l.m2g_polygon_area.argtypes=[_DPTR,ct.c_int];l.m2g_polygon_area.restype=ct.c_double
    return l

def ptr(a):return a.ctypes.data_as(_DPTR)

def clip_halfplane(poly,direction,threshold):
    p=np.ascontiguousarray(poly,np.float64);d=np.ascontiguousarray(direction,np.float64)
    out=np.empty((len(p)+2,2),np.float64)
    n=library().m2g_clip_halfplane(ptr(p),len(p),ptr(d),float(threshold),ptr(out),len(out))
    if n<0:raise ArithmeticError('Native polygon clip failed')
    return out[:n]

def clip_box_areas(poly,lows,highs):
    p=np.ascontiguousarray(poly,np.float64);a=np.ascontiguousarray(lows,np.float64);b=np.ascontiguousarray(highs,np.float64)
    out=np.empty(len(a),np.float64)
    if library().m2g_clip_box_areas(ptr(p),len(p),ptr(a),ptr(b),len(a),ptr(out)):
        raise ArithmeticError('Native box clipping failed')
    return out

def polygon_area(poly):
    p=np.ascontiguousarray(poly,np.float64)
    a=library().m2g_polygon_area(ptr(p),len(p))
    if a<0:raise ArithmeticError('Native polygon area failed')
    return float(a)

def polygon_moments(poly):
    p=np.ascontiguousarray(poly,np.float64);out=np.empty(6,np.float64)
    if library().m2g_polygon_moments(ptr(p),len(p),ptr(out)):raise ValueError('Degenerate polygon')
    return float(out[0]),out[1:3].copy(),np.array([[out[3],out[4]],[out[4],out[5]]])

class ExactTile:
    def __init__(self,levels,width,height):
        # Retain arrays and C pointers for the lifetime of a texture pyramid.
        self.levels=[np.ascontiguousarray(v,np.float32) for v in levels]
        self.pointers=(_FPTR*len(levels))(*(v.ctypes.data_as(_FPTR) for v in self.levels))
        self.hs=np.asarray([v.shape[0] for v in self.levels],np.int32)
        self.ws=np.asarray([v.shape[1] for v in self.levels],np.int32)
        self.width=width;self.height=height
        self.lib=library()
    def __call__(self,pixel_poly):
        p=np.ascontiguousarray(pixel_poly,np.float64);out=np.empty(8,np.float64)
        if self.lib.m2g_tile_exact(ptr(p),len(p),self.pointers,self.hs.ctypes.data_as(_IPTR),
                                  self.ws.ctypes.data_as(_IPTR),len(self.levels),self.width,self.height,ptr(out)):
            raise ArithmeticError('Native tile integration failed')
        return out[:7],float(out[7])
