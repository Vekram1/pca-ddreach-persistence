"""Numerical contracts for the preregistered geometry comparison."""
import numpy as np


def score_error_paths(errors, center, basis, scales, shape):
    errors=np.asarray(errors,dtype=float)
    center,basis,scales=_geometry(center,basis,scales,shape)
    if errors.ndim!=3 or errors.shape[1:]!=center.shape or not np.isfinite(errors).all():
        raise ValueError('Expected finite sample-by-time-by-state errors')
    scores=np.zeros(len(errors))
    for q in range(len(center)):
        z=np.abs((errors[:,q]-center[q])@basis[q])/scales[q]
        step=z.max(axis=1) if shape=='box' else np.hypot.reduce(z,axis=1)
        scores=np.maximum(scores,step)
    return scores


def error_supports(center, basis, scales, directions, radius, shape):
    center,basis,scales=_geometry(center,basis,scales,shape)
    directions=np.asarray(directions,dtype=float)
    if (directions.ndim!=2 or directions.shape[1]!=center.shape[1]
            or not np.isfinite(directions).all() or not np.isfinite(radius) or radius<0):
        raise ValueError('Expected finite matching directions and a nonnegative radius')
    projection=np.einsum('jd,tdk->tjk',directions,basis)*scales[:,None,:]
    half=radius*(np.abs(projection).sum(axis=2) if shape=='box' else np.hypot.reduce(projection,axis=2))
    middle=center@directions.T
    return middle-half,middle+half


def directional_model(net, directions):
    directions=np.asarray(directions,dtype=float)
    if directions.ndim!=2 or directions.shape[1]!=net['W2'].shape[0] or not np.isfinite(directions).all():
        raise ValueError('Direction dimension must match network outputs')
    return dict(W1=net['W1'],b1=net['b1'],W2=directions@net['W2'],b2=directions@net['b2'].ravel())


def _geometry(center,basis,scales,shape):
    center,basis,scales=[np.asarray(x,dtype=float) for x in [center,basis,scales]]
    if (center.ndim!=2 or not center.size or scales.shape!=center.shape
            or basis.shape!=(len(center),center.shape[1],center.shape[1])
            or np.any(scales<=0) or any(not np.isfinite(x).all() for x in [center,basis,scales])
            or shape not in ['box','ellipsoid']
            or not np.allclose(basis.transpose(0,2,1)@basis,np.eye(center.shape[1]),atol=1e-12,rtol=0)):
        raise ValueError('Expected positive scales, full orthonormal bases and a supported shape')
    return center,basis,scales


def load_geometries(root):
    with np.load(root/'output/pca/hover_family_v2/geometry.npz') as z:g={k:z[k].copy() for k in z.files}
    with np.load(root/'output/extensions/geometry_ablation_v1/geometry.npz') as z:axis=z['axis_scales'].copy()
    identity=np.broadcast_to(np.eye(12),(100,12,12))
    result={}
    for name in ['axis_box','axis_ellipsoid','pca_box','pca_ellipsoid','pca_cov_ellipsoid']:
        scales=np.sqrt(g['eigenvalues']) if name=='pca_cov_ellipsoid' else axis if name.startswith('axis') else g['omega']
        basis=identity if name.startswith('axis') else g['basis']
        shape='box' if name.endswith('box') else 'ellipsoid'
        _geometry(g['mean'],basis,scales,shape)
        result[name]=dict(center=g['mean'],basis=basis,scales=scales,shape=shape)
    return result
