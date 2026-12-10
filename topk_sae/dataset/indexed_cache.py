"""Read-only sequence-indexed view of existing activation memmaps."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from topk_sae.dataset.memmap_dataset import ActivationMemmap

class IndexedActivationCache:
    def __init__(self,manifest):
        self.manifest_path=Path(manifest);self.index=pd.read_csv(manifest)
        required={'embedding_path','metadata_path','embedding_offset','valid_token_count','residue_count','source_sequence_id','source_split'}
        if required-set(self.index):raise ValueError('Incomplete indexed cache manifest')
        if self.index.empty:raise ValueError('Empty activation index')
        self.stops=np.cumsum(self.index.valid_token_count.to_numpy(dtype=np.int64));self.starts=np.r_[0,self.stops[:-1]]
        self.caches={}
        for (binary,meta),group in self.index.groupby(['embedding_path','metadata_path']):
            cache=ActivationMemmap(binary,meta)
            if cache.meta.get('model_name')!='Profluent-Bio/progen3-112m':raise ValueError('Wrong backbone cache')
            if cache.meta.get('dtype') not in {'float16','float32'}:raise ValueError('Unsupported cache precision')
            if cache.dim!=384 or cache.meta['hidden_index']!=6:raise ValueError('Wrong hidden representation')
            if Path(binary).stat().st_size!=int(np.prod(cache.shape))*np.dtype(cache.dtype).itemsize:raise ValueError('Cache byte size mismatch')
            if (group.embedding_offset<0).any() or ((group.embedding_offset+group.valid_token_count)>len(cache)).any():raise ValueError('Offset outside cache')
            if not (group.valid_token_count==group.residue_count+4).all():raise ValueError('Special-token count mismatch')
            self.caches[binary]=cache
        self._paths=self.index.embedding_path.to_numpy();self._offsets=self.index.embedding_offset.to_numpy(dtype=np.int64)
    def __len__(self):return int(self.stops[-1])
    def __getitem__(self,indices):
        if isinstance(indices,slice):indices=np.arange(*indices.indices(len(self)))
        indices=np.asarray(indices,dtype=np.int64);shape=indices.shape;flat=indices.reshape(-1)
        if np.any(flat<0) or np.any(flat>=len(self)):raise IndexError('Logical activation index outside corpus')
        seq=np.searchsorted(self.stops,flat,side='right');physical=self._offsets[seq]+flat-self.starts[seq]
        result=np.empty((len(flat),384),dtype=np.float16)
        for path in np.unique(self._paths[seq]):
            mask=self._paths[seq]==path;result[mask]=self.caches[path].get_rows(physical[mask])
        return result.reshape(*shape,384)
    def sequence(self,index,residues_only=False):
        row=self.index.iloc[index];a=int(row.embedding_offset);b=a+int(row.valid_token_count)
        # Extraction forward CLM contract: BOS, term1, residues..., term2, EOS.
        if residues_only:a+=2;b-=2
        return self.caches[row.embedding_path].get_rows(np.arange(a,b))

class CoverageSampler:
    """Shuffle all eligible logical tokens without replacement before revisiting any."""
    def __init__(self,n,seed=42):
        if n<=0:raise ValueError('Empty coverage population')
        self.n=n;self.rng=np.random.default_rng(seed);self.order=self.rng.permutation(n);self.offset=0;self.processed=0;self.epochs=0
    def next(self,count):
        if count<=0:raise ValueError('Batch must be positive')
        pieces=[];remaining=count
        while remaining:
            take=min(remaining,self.n-self.offset);pieces.append(self.order[self.offset:self.offset+take]);self.offset+=take;remaining-=take
            if self.offset==self.n:self.epochs+=1;self.order=self.rng.permutation(self.n);self.offset=0
        self.processed+=count
        return np.concatenate(pieces)
    def state_dict(self):return {'n':self.n,'rng':self.rng.bit_generator.state,'order':self.order,'offset':self.offset,'processed':self.processed,'epochs':self.epochs}
    def load_state_dict(self,state):
        if state['n']!=self.n:raise ValueError('Coverage population changed')
        self.rng.bit_generator.state=state['rng'];self.order=state['order'];self.offset=state['offset'];self.processed=state['processed'];self.epochs=state['epochs']
    @property
    def unique_tokens_encountered(self):return min(self.processed,self.n)
