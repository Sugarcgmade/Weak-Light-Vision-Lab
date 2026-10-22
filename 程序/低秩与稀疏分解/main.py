"""分解为低秩 L、稀疏 S 和剩余 N；epsilon 使用原灰度单位的矩阵范数。"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from 程序.读写 import load_grayscale,save
from 程序.低秩与稀疏分解.stable_pcp import decompose


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image',type=Path)
    ap.add_argument('--epsilon',type=float,required=True,help='允许的剩余噪声 Frobenius 范数，非单像素标准差')
    ap.add_argument('--weight',type=float,default=None)
    ap.add_argument('--max-side',type=int,default=0)
    ap.add_argument('--output-dir',type=Path,default=Path('输出/低秩与稀疏分解'))
    args=ap.parse_args()
    y=load_grayscale(args.image,args.max_side)
    low,sparse,diagnostics=decompose(y,args.epsilon,args.weight)
    save(args.image,args.output_dir,y,dict(L=low,S=sparse,N=y-low-sparse),low+sparse,
         dict(epsilon=args.epsilon,weight=args.weight,max_side=args.max_side,diagnostics=diagnostics))
