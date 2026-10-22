"""只共用读图和保存结果，不混合各方法的分解算法。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from 程序.SVD分解.svd_decomposition import load_grayscale, create_run_dir


def save(source, base, original, parts, result, parameters):
    out=create_run_dir(Path(base))
    np.savez_compressed(out/'实际系数.npz',original=original,result=result,**parts)
    lo,hi=float(original.min()),float(original.max())
    span=max(hi-lo,1e-15)
    def preview(x):
        return np.rint(255*np.clip((x-lo)/span,0,1)).astype(np.uint8)
    Image.fromarray(preview(original)).save(out/'原图.png')
    Image.fromarray(preview(result)).save(out/'重构结果.png')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus']=False
    panels=[('原图',original),*parts.items(),('重构结果',result)]
    cols=3
    fig,axes=plt.subplots((len(panels)+cols-1)//cols,cols,figsize=(12,3.8*((len(panels)+cols-1)//cols)))
    limit=max(max(float(np.abs(x).max()) for x in parts.values()),1e-15)
    for ax in axes.flat: ax.axis('off')
    for ax,(name,x) in zip(axes.flat,panels):
        if name in parts:
            ax.imshow(x,cmap='gray',vmin=-limit,vmax=limit)
            Image.fromarray(np.rint(127.5+127.5*x/limit).clip(0,255).astype(np.uint8)).save(out/f'{name}.png')
        else: ax.imshow(x,cmap='gray',vmin=lo,vmax=hi if hi>lo else lo+1)
        ax.set_title(name)
    fig.suptitle('分量共用对称色标；原图与重构共用原图范围',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.95))
    fig.savefig(out/'对比图.png',dpi=140)
    plt.close(fig)
    metadata=dict(source=str(Path(source).resolve()),parameters=parameters,shape=list(original.shape),
                  dtype='float64',preview_range=[lo,hi],component_preview_limit=limit)
    (out/'参数.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(out.resolve())
    return out
