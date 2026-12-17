"""Full-basis PCA residual geometry and normalized trajectory scores."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResidualGeometry:
    mean: np.ndarray
    basis: np.ndarray  # columns are principal directions in physical units
    eigenvalues: np.ndarray
    omega: np.ndarray


def fit_residual_geometry(errors):
    errors = np.asarray(errors,dtype=np.float64)
    if errors.ndim!=2 or errors.shape[0]<2 or errors.shape[1]<1 or not np.isfinite(errors).all():
        raise ValueError('Residuals must be a finite sample-by-coordinate array with at least two samples')
    mean = errors.mean(axis=0)
    centered = errors-mean
    covariance = centered.T@centered/len(errors)
    if not np.isfinite(covariance).all():
        raise ValueError('Nonfinite residual covariance')
    eigenvalues,basis = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues,basis = eigenvalues[order],basis[:,order]
    tolerance = 32*np.finfo(float).eps*len(mean)*max(np.max(np.abs(eigenvalues)),np.finfo(float).tiny)
    if np.min(eigenvalues)<-tolerance:
        raise ValueError('Residual covariance is not positive semidefinite')
    eigenvalues = np.maximum(eigenvalues,0)
    # Eigenvector signs are arbitrary. Use a reproducible sign convention;
    # no principal directions are discarded, even for a zero eigenvalue.
    largest = basis[np.argmax(np.abs(basis),axis=0),np.arange(len(mean))]
    basis *= np.where(largest<0,-1.,1.)
    principal = centered@basis
    return ResidualGeometry(mean,basis,eigenvalues,np.abs(principal).max(axis=0))


def transform_residuals(errors,geometry):
    errors = np.asarray(errors,dtype=np.float64)
    if errors.ndim!=2 or errors.shape[1]!=len(geometry.mean) or not np.isfinite(errors).all():
        raise ValueError('Residual dimensions must match geometry and all values must be finite')
    return (errors-geometry.mean)@geometry.basis


def reconstruct_residuals(principal,geometry):
    return np.asarray(principal)@geometry.basis.T+geometry.mean


def residual_scores(errors,geometry):
    magnitudes = np.abs(transform_residuals(errors,geometry))
    normalized = np.divide(magnitudes,geometry.omega,out=np.zeros_like(magnitudes),where=geometry.omega>0)
    normalized[(geometry.omega==0)[None,:] & (magnitudes>0)] = np.inf
    return normalized.max(axis=1)


def trajectory_scores(errors,geometries):
    errors = np.asarray(errors,dtype=np.float64)
    if errors.ndim!=3 or errors.shape[1]!=len(geometries) or not geometries:
        raise ValueError('Expected sample-by-segment-by-coordinate residuals')
    scores = np.zeros(len(errors))
    for q,geometry in enumerate(geometries):
        scores = np.maximum(scores,residual_scores(errors[:,q,:],geometry))
    return scores


def projection_bounds(geometry,directions,radius=1.):
    directions = np.atleast_2d(np.asarray(directions,dtype=np.float64))
    if directions.shape[1]!=len(geometry.mean) or not np.isfinite(directions).all() or not np.isfinite(radius) or radius<0:
        raise ValueError('Invalid projection directions or radius')
    center = directions@geometry.mean
    half_width = radius*(np.abs(directions@geometry.basis)@geometry.omega)
    return center-half_width,center+half_width


def projection_area(geometry,coordinates,radius=1.):
    """Exact area of a two-state projection of the full oriented box."""
    if len(coordinates)!=2 or coordinates[0]==coordinates[1] or not np.isfinite(radius) or radius<0:
        raise ValueError('Expected two distinct coordinates and a nonnegative finite radius')
    generators = geometry.basis[list(coordinates),:]*geometry.omega[None,:]*radius
    cross = generators[0,:,None]*generators[1,None,:]-generators[1,:,None]*generators[0,None,:]
    return float(4*np.triu(np.abs(cross),k=1).sum())
