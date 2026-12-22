"""Explicit population-first descriptive Pareto frontiers (all objectives minimize)."""
import numpy as np

def nondominated_mask(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[1]<1:raise ValueError('Expected rows of objectives')
    finite=np.isfinite(values).all(axis=1);result=np.zeros(len(values),dtype=bool);points=values[finite]
    result[np.flatnonzero(finite)]=[not np.any(np.all(points<=p,axis=1)&np.any(points<p,axis=1)) for p in points]
    return result

def population_front(frame,objectives,eligible=None):
    population=frame if eligible is None else frame.loc[eligible]
    return population.loc[nondominated_mask(population[objectives].to_numpy())].copy()
