"""四层样条小波分解；默认只将 D1 减半。"""
import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from 程序.读写 import load_grayscale,save


def decompose(y,order=3,levels=4):
    if order not in (1,3,5,7,9) or not 1<=levels<=10:
        raise ValueError('核阶数为1/3/5/7/9，层数为1～10')
    current=np.asarray(y,dtype=np.float64)
    if current.ndim!=2 or not current.size or not np.isfinite(current).all():
        raise ValueError('输入必须为非空有限二维数组')
    kernel=np.array([comb(order+1,k) for k in range(order+2)])/2.**(order+1)
    parts={}
    for level in range(levels):
        h=np.zeros((len(kernel)-1)*2**level+1)
        h[::2**level]=kernel
        smooth=convolve1d(convolve1d(current,h,axis=0,mode='reflect'),h,axis=1,mode='reflect')
        parts[f'D{level+1}']=current-smooth
        current=smooth
    parts[f'C{levels}']=current
    return parts


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image',type=Path,nargs='?',default=Path('输入图片/complex_noise.png'))
    ap.add_argument('--order',type=int,choices=[1,3,5,7,9],default=3)
    ap.add_argument('--levels',type=int,default=4)
    ap.add_argument('--d1-weight',type=float,default=.5)
    ap.add_argument('--output-dir',type=Path,default=Path('输出/小波分解'))
    args=ap.parse_args()
    if not np.isfinite(args.d1_weight): ap.error('权重必须是有限值')
    y=load_grayscale(args.image)
    parts=decompose(y,args.order,args.levels)
    np.testing.assert_allclose(sum(parts.values()),y,atol=1e-10,rtol=1e-12)
    # 相同权重不表示相同系数；改变核阶数会改变 D1 本身。
    result=sum(parts.values())+(args.d1_weight-1)*parts['D1']
    save(args.image,args.output_dir,y,parts,result,dict(order=args.order,levels=args.levels,
         d1_weight=args.d1_weight,other_weights=1,boundary='reflect'))
