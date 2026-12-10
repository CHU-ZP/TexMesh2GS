"""Forward, threshold-controlled textured-triangle SH0 initialization."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
from numpy.lib.format import open_memmap
from scipy.spatial.transform import Rotation

from .io import DTYPE,SH_C0,_write_ply_header
from .color import srgb_to_linear,linear_to_srgb
from .mesh_geometry import extract_geometry
from .io import digest
from .texture_partition import (PartitionSettings,TrianglePartition,triangle_frames,extent_area,tangent_aspect_ratio,
                                DEFAULT_SPLIT_THRESHOLD,DEFAULT_SIGMA_MULTIPLIER)
from .texture_pyramid import TextureCache,linear_lookup,QUAD_BARY,QUAD_WEIGHT

METHOD='texture_partition_tensor_v1'
CHUNK=32768
DEFAULT_NORMALIZATION_ALPHA=.5


def mixed_reference_scale_squared(triangles,groups,scene_scale_squared,alpha):
    """One mixed squared diagonal per material group; merge bounds by Mesh object."""
    if not np.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('Normalization alpha must be in [0,1]')
    if not np.isfinite(scene_scale_squared) or scene_scale_squared<=0:
        raise ValueError('Scene squared diagonal must be positive and finite')
    bounds={}
    for group in groups:
        first,last=group['faces']
        if first==last:continue
        key=group['object_index']
        t=triangles[first:last]
        lo=t.min((0,1)).astype(np.float64);hi=t.max((0,1)).astype(np.float64)
        if key in bounds:
            lo=np.minimum(lo,bounds[key][0]);hi=np.maximum(hi,bounds[key][1])
        bounds[key]=(lo,hi)
    reference={}
    for key,(lo,hi) in bounds.items():
        mesh_sq=float(np.square(hi-lo).sum())
        if not np.isfinite(mesh_sq) or mesh_sq<=0:
            raise ValueError('Mesh squared diagonal must be positive and finite')
        reference[key]=scene_scale_squared**(1-alpha)*mesh_sq**alpha
    return np.array([reference.get(g['object_index'],scene_scale_squared) for g in groups])


def face_keep_probabilities(areas,reference_scale_squared,min_face_area_ratio):
    """Area-proportional retention below the mixed-normalized threshold."""
    if min_face_area_ratio is None:return np.ones_like(areas,dtype=np.float64)
    return np.clip(np.asarray(areas,np.float64)/(min_face_area_ratio*reference_scale_squared),0.,1.)


def face_uniform(face_ids,seed=0):
    """Stateless SplitMix64: stable per original triangle, independent of chunking."""
    if not isinstance(seed,(int,np.integer)) or not 0<=seed<2**64:
        raise ValueError('Face sampling seed must be a uint64 integer')
    x=np.asarray(face_ids,dtype=np.uint64)^np.uint64(seed)
    x=x+np.uint64(0x9E3779B97F4A7C15)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    x=x^(x>>np.uint64(31))
    return (x>>np.uint64(11)).astype(np.float64)*2.**-53


def keep_face_mask(areas,reference_scale_squared,min_face_area_ratio,*,face_ids=None,
                   mode='probabilistic',seed=0):
    if mode not in ('probabilistic','hard'):
        raise ValueError('Face sampling mode must be probabilistic or hard')
    if min_face_area_ratio is None:return np.ones_like(areas,dtype=bool)
    if mode=='hard':
        return np.asarray(areas)>=min_face_area_ratio*reference_scale_squared
    p=face_keep_probabilities(areas,reference_scale_squared,min_face_area_ratio)
    if face_ids is None or np.shape(face_ids)!=p.shape:
        raise ValueError('Probability sampling requires original face ids')
    return face_uniform(face_ids,seed)<p


def _direct_colors(rgb,uv,constant):
    if rgb is None:
        return np.broadcast_to(constant,(len(uv),3)).copy()
    # Seven forward texture taps, all strictly within the parent UV triangle.
    # Geometry-error upper bound already guarantees these faces cannot split.
    q=np.einsum('ki,nij->nkj',QUAD_BARY,uv).reshape(-1,2)
    tex=linear_lookup(rgb,q).reshape(len(uv),len(QUAD_WEIGHT),3)
    return np.einsum('k,nkc->nc',QUAD_WEIGHT,tex)


def _pack(triangles,local,basis,normal,areas,ids,centers,covariance,
          colors,leaf_areas,sigma_multiplier,opacity):
    # Compute geometry covariance eigenvectors in the actual tangent plane.
    values,vectors=np.linalg.eigh(covariance)
    major=values[:,1]
    if not np.isfinite(values).all() or np.any(major<=0):
        raise ValueError('Invalid leaf covariance')
    # Retain numerically thin slivers with a positive minor eigenvalue.
    minor=np.maximum(values[:,0],major*1e-16)
    scales=sigma_multiplier*np.sqrt(np.column_stack((major,minor)))
    first=np.einsum('nck,nk->nc',basis[ids],vectors[:,:,1])
    first/=np.linalg.norm(first,axis=1)[:,None]
    n=normal[ids]
    second=np.cross(n,first)
    second/=np.linalg.norm(second,axis=1)[:,None]
    quats=Rotation.from_matrix(np.stack((first,second,n),axis=-1)).as_quat(scalar_first=True)
    frozen=(scales[:,1]<1e-6)|(scales[:,1]<1e-4*scales[:,0])
    # Like the current raster initializer, raw splats are very thin. Frozen
    # slivers use the normal-thickness convention expected by the trainer.
    thickness=np.where(frozen,.02*scales[:,1],1e-7*scales[:,1])
    system=np.swapaxes(local[ids,1:]-local[ids,:1],1,2)
    xy=np.linalg.solve(system,(centers-local[ids,0])[...,None])[...,0]
    b=np.column_stack((1-xy.sum(1),xy))
    if not np.isfinite(b).all() or b.min()<-1e-5:
        raise ValueError('Partition centroid outside its source triangle')
    b=np.maximum(b,0);b/=b.sum(1,keepdims=True)
    t=triangles[ids]
    world=np.einsum('ni,nij->nj',b,t)
    edges=np.linalg.norm(t[:,[1,2,0]]-t[:,[2,0,1]],axis=-1)
    altitudes=2*areas[ids,None]/np.maximum(edges,1e-300)
    boundary=(b*altitudes).min(1)<1.5*np.sqrt(leaf_areas)
    srgb=linear_to_srgb(colors.clip(0,1)).clip(0,1)
    rows=np.empty(len(ids),dtype=DTYPE)
    for i,k in enumerate('xyz'):
        rows[k]=world[:,i];rows['n'+k]=n[:,i]
        rows[f'f_dc_{i}']=(srgb[:,i]-.5)/SH_C0
        rows[f'scale_{i}']=np.log(scales[:,i] if i<2 else thickness)
    for i in range(4):rows[f'rot_{i}']=quats[:,i]
    rows['opacity']=math.log(opacity/(1-opacity))
    if not np.isfinite(rows.view(np.float32)).all():
        raise ValueError('Nonfinite output PLY rows')
    return rows,b[:,:2],boundary,int(frozen.sum())


def initialize_texture_partition(source,output_dir,*,split_threshold=DEFAULT_SPLIT_THRESHOLD,
        geometry_weight=1.,texture_weight=1.,sigma_multiplier=DEFAULT_SIGMA_MULTIPLIER,
        opacity=.99,boundary_level=3,max_leaf_area_ratio=None,
        min_face_area_ratio=None,normalization_alpha=DEFAULT_NORMALIZATION_ALPHA,
        face_sampling_mode='probabilistic',face_sampling_seed=0,
        extent_aware_area_limit=False,extent_normalization_alpha=0.,
        max_leaf_aspect_ratio=None,aspect_min_extent_ratio=None,defer_forced_texture=False,
        native_texture=True,native_geometry=True,certified_leaf_quadrature=True,
        geometry_multi_cut=False,partition_workers=1,cuda_geometry=False,cuda_leaf_colors=False,cuda_texture_queries=False,
        cuda_pyramid=False,bulk_leaf_assembly=False,buffered_writes=False,cuda_direct_sampling=False,cuda_frames_pack=False,initializer_profile=None,
        experiment_direction='legacy',local_texture_rms=None,local_texture_min_extent_ratio=3e-6,local_aspect_guard=4.,cuda_local_refinement=False):
    from .weighted_integration import WeightedLegacyPartition,display_gate,root_gate
    from .direction import DirectionSettings,DirectionPartition
    from .local_partition import DisplayCache
    from .local_cuda import CudaDisplayCache,refine,geometry_refine,root_leaves
    if cuda_local_refinement and (not cuda_geometry or experiment_direction!='balanced'):
        raise ValueError('CUDA local refinement requires the balanced CUDA mode')
    if experiment_direction not in ('legacy','balanced_only','dominant','balanced'):
        raise ValueError('Invalid experiment direction')
    local_enabled=local_texture_rms is not None
    if local_enabled != (experiment_direction in ('dominant','balanced')):
        raise ValueError('Local modes require local texture RMS')
    if local_enabled and partition_workers!=1:
        raise ValueError('Local experimental path currently uses one CPU worker')
    source=Path(source).resolve(strict=True);output=Path(output_dir).resolve()
    if output.exists():raise FileExistsError(f'Output already exists: {output}')
    if not np.isfinite(sigma_multiplier) or sigma_multiplier<=0 or not 0<opacity<1:
        raise ValueError('Positive finite sigma multiplier and opacity in (0,1) required')
    if not isinstance(boundary_level,int) or not 0<=boundary_level<=8:
        raise ValueError('Boundary level must be between 0 and 8')
    if not np.isfinite(normalization_alpha) or not 0<=normalization_alpha<=1:
        raise ValueError('Normalization alpha must be in [0,1]')
    if min_face_area_ratio is not None and not (np.isfinite(min_face_area_ratio) and min_face_area_ratio>0):
        raise ValueError('Minimum face area ratio must be positive and finite')
    if face_sampling_mode not in ('probabilistic','hard'):
        raise ValueError('Face sampling mode must be probabilistic or hard')
    if not isinstance(face_sampling_seed,(int,np.integer)) or not 0<=face_sampling_seed<2**64:
        raise ValueError('Face sampling seed must be a uint64 integer')
    face_sampling_seed=int(face_sampling_seed)
    if not np.isfinite(extent_normalization_alpha) or not 0<=extent_normalization_alpha<=1:
        raise ValueError('Extent normalization alpha must be in [0,1]')
    if not isinstance(partition_workers,int) or partition_workers<1:
        raise ValueError('Partition workers must be a positive integer')
    if cuda_frames_pack and not cuda_geometry:
        raise ValueError('CUDA frame packing requires CUDA geometry')
    if cuda_direct_sampling and not cuda_geometry:
        raise ValueError('CUDA direct sampling requires CUDA geometry')
    if cuda_pyramid and not cuda_texture_queries:
        raise ValueError('CUDA pyramid construction requires CUDA texture queries')
    if bulk_leaf_assembly and not cuda_geometry:
        raise ValueError('Bulk leaf assembly requires CUDA geometry')
    if cuda_texture_queries and (not cuda_geometry or not native_texture):
        raise ValueError('CUDA texture queries require CUDA geometry and native texture')
    if cuda_leaf_colors and not cuda_geometry:
        raise ValueError('CUDA leaf colors require CUDA geometry')
    if cuda_geometry and (not extent_aware_area_limit or not defer_forced_texture or not native_geometry
                          or not certified_leaf_quadrature or geometry_multi_cut or max_leaf_aspect_ratio is not None
                          or partition_workers!=1):
        raise ValueError('CUDA geometry requires the frozen v1 extent, deferred texture, native geometry, certified leaf and single-worker settings')
    if extent_normalization_alpha and not extent_aware_area_limit:
        raise ValueError('Mixed extent normalization requires extent-aware area limit')
    if max_leaf_aspect_ratio is not None and aspect_min_extent_ratio is None:
        aspect_min_extent_ratio=min_face_area_ratio
    output.parent.mkdir(parents=True,exist_ok=True)
    source_hash=digest(source);start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}.partition-',dir=output.parent) as work:
        work=Path(work);stage=work/'model';stage.mkdir()
        tick=time.perf_counter()
        tri,uv,groups,images,geometry=extract_geometry(source,stage/'surface_metadata')
        if not len(tri):raise ValueError('No nondegenerate source triangles')
        geometry_s=time.perf_counter()-tick
        bounds=np.asarray(geometry['source_bounds'],np.float64)
        scale_squared=float(np.square(bounds[1]-bounds[0]).sum())
        settings_cls=DirectionSettings if local_enabled else PartitionSettings
        local_options=dict(local_texture_rms=local_texture_rms,local_texture_min_extent_ratio=local_texture_min_extent_ratio,
                           direction_mode=experiment_direction,aspect_guard=local_aspect_guard) if local_enabled else {}
        base_settings=settings_cls(scale_squared,split_threshold,geometry_weight,texture_weight,
                                   max_leaf_area_ratio=max_leaf_area_ratio,
                                   extent_aware_area_limit=extent_aware_area_limit,
                                   max_leaf_aspect_ratio=max_leaf_aspect_ratio,
                                   aspect_min_extent_ratio=aspect_min_extent_ratio,
                                   defer_forced_texture=defer_forced_texture,
                                   native_geometry=native_geometry,certified_leaf_quadrature=certified_leaf_quadrature,
                                   geometry_multi_cut=geometry_multi_cut,**local_options)
        refs=(mixed_reference_scale_squared(tri,groups,scale_squared,normalization_alpha)
              if min_face_area_ratio is not None else None)
        extent_refs=(mixed_reference_scale_squared(tri,groups,scale_squared,extent_normalization_alpha)
                     if extent_aware_area_limit and extent_normalization_alpha else None)
        frame_cache=None
        if cuda_frames_pack:
            from .texture_pack_cuda import CudaFrameCache,PackBuffer
            frame_cache=CudaFrameCache(tri)
        gpu=None
        if cuda_geometry:
            from .texture_cuda import CudaGeometry,LeafArrays,cuda_direct_colors
            gpu=CudaGeometry(tri,groups,images,refs,extent_refs,base_settings,min_face_area_ratio,
                             face_sampling_mode,face_sampling_seed,uv,color_enabled=cuda_leaf_colors,query_enabled=cuda_texture_queries,frame_cache=frame_cache)
        from .blend import load_texture
        cache=TextureCache(load_texture,boundary_level=boundary_level,native=native_texture,cuda_pyramid=cuda_pyramid)
        display_cls=CudaDisplayCache if cuda_local_refinement else DisplayCache
        display_cache=display_cls(boundary_level=boundary_level,native=native_texture) if local_enabled else None
        cuda_local_stats={'status_counts':{},'runtime_failures':[]}
        def record_local(batch):
            for k,v in batch.timing.items():
                if k=='status_counts':
                    for code,n in v.items():cuda_local_stats[k][code]=cuda_local_stats[k].get(code,0)+n
                else:cuda_local_stats[k]=cuda_local_stats.get(k,0)+v
        weighted_calls=local_splits=local_only=guard_fallbacks=0
        local_gate_queries=local_gate_invalid=local_gate_blocked_roots=local_cpu_faces=0
        local_gate_seconds=0.
        count=split_faces=direct_faces=partitioned_faces=splits=region_evaluations=directions=stops=frozen=0
        max_leaf_error=max_leaf_area=max_leaf_extent=max_points=0;surface_area=0.;tex_query_count=0;tex_fallback_count=0
        area_limit_splits=area_only_splits=sampled_faces=0
        extent_limit_splits=extent_only_splits=aspect_limit_splits=aspect_only_splits=deferred_texture_regions=0
        max_extent_reference_ratio=max_leaf_aspect=0.
        certified_leaf_quadrature_count=multi_cut_events=0
        aspect_over_count=aspect_over_above_floor=0
        skipped_surface_area=0.
        below_threshold_faces=retained_below_threshold_faces=0
        expected_retained_below_threshold_faces=0.
        cuda_direct_seconds=0.;cuda_direct_count=0
        below_threshold_area=retained_below_threshold_area=0.
        paths=[work/name for name in ('rows.bin','faces.bin','bary.bin','boundary.bin')]
        tick=time.perf_counter()
        with ExitStack() as st:
            streams=[st.enter_context(path.open('wb',buffering=1024*1024 if buffered_writes else -1)) for path in paths]
            pack_buffer=PackBuffer(frame_cache,streams,sigma_multiplier,opacity,buffered_writes) if frame_cache is not None else None
            pool=st.enter_context(ThreadPoolExecutor(max_workers=partition_workers)) if partition_workers>1 else None
            for index,(group,image) in enumerate(zip(groups,images,strict=True)):
                first,last=group['faces']
                if first==last:continue
                settings=(replace(base_settings,extent_scale_squared=float(extent_refs[index]))
                          if extent_refs is not None else base_settings)
                const=srgb_to_linear(np.asarray(group['color'],np.float64)).clip(0,1)
                rgb,pyramid=cache.get(image) if image is not None else (None,None)
                if gpu is not None:gpu.prepare_group(first,last,rgb,settings)
                display=None;refined_geometry=None
                blocked=np.empty(0,np.int32)
                if gpu is not None and rgb is not None and local_enabled:
                    ts=time.perf_counter()
                    left,right=np.searchsorted(gpu.ids,[first,last])
                    ls,le=gpu.offsets[[left,right]]
                    leaf_gpu=gpu.leaves[ls:le];m_gpu=leaf_gpu['moment']
                    active=settings.local_active(gpu._cov(m_gpu),m_gpu[:,0])
                    candidate=leaf_gpu[active]
                    if len(candidate):
                        display=display_cache.get(image,rgb)
                        owners=candidate['root']
                        bad,invalid=display_gate(display,candidate,gpu.local[owners],gpu.uv[owners],local_texture_rms)
                        local_gate_queries+=len(candidate);local_gate_invalid+=invalid
                        blocked=np.unique(owners[bad])
                        local_gate_blocked_roots+=len(blocked)
                        # Existing geometry/terminal color path remains valid only
                        # when every local leaf passes the additional RMS test.
                        gpu.group_prepared[blocked]=False
                    local_gate_seconds+=time.perf_counter()-ts
                    if cuda_local_refinement and len(blocked):
                        if pyramid is None:rgb,pyramid=cache.get(image,need_pyramid=True)
                        try:
                            refined_geometry=geometry_refine(gpu,blocked,rgb,pyramid,display,settings,tri)
                            record_local(refined_geometry)
                        except RuntimeError as exc:
                            cuda_local_stats['runtime_failures'].append(str(exc))
                q0=pyramid.queries if pyramid is not None else 0
                f0=pyramid.fallback_queries if pyramid is not None else 0
                if gpu is not None and rgb is not None and gpu.has_queries(first,last):
                    if pyramid is None:rgb,pyramid=cache.get(image,need_pyramid=True)
                    gpu.prepare_queries(first,last,pyramid,settings)
                for begin in range(first,last,CHUNK):
                    end=min(last,begin+CHUNK);t=tri[begin:end];u=uv[begin:end]
                    loc,basis,norm,a,mean,cov=(frame_cache.get(begin,end) if frame_cache is not None else triangle_frames(t))
                    surface_area+=float(a.sum())
                    source_ids=np.arange(begin,end,dtype=np.int32)
                    if refs is not None:
                        below=a<min_face_area_ratio*refs[index]
                        keep=keep_face_mask(a,refs[index],min_face_area_ratio,face_ids=source_ids,
                                            mode=face_sampling_mode,seed=face_sampling_seed)
                        below_threshold_faces+=int(below.sum())
                        retained_below_threshold_faces+=int((below&keep).sum())
                        below_threshold_area+=float(a[below].sum())
                        retained_below_threshold_area+=float(a[below&keep].sum())
                        if face_sampling_mode=='probabilistic':
                            expected_retained_below_threshold_faces+=float(face_keep_probabilities(
                                a[below],refs[index],min_face_area_ratio).sum())
                        skipped_surface_area+=float(a[~keep].sum())
                        if not keep.any():continue
                        if not keep.all():
                            t,u,loc,basis,norm,a,mean,cov,source_ids=(
                                v[keep] for v in (t,u,loc,basis,norm,a,mean,cov,source_ids))
                    sampled_faces+=len(t)
                    # Every channel in [0,1] has variance <= 1/4. For tiny
                    # regions this upper bound certifies no split regardless of
                    # texture, avoiding per-face hierarchy traversal.
                    upper=settings.error(a,cov,.25 if rgb is not None else 0.)
                    direct=~settings.needs_split(a,upper,cov)
                    refined_direct=None
                    if local_enabled and rgb is not None:
                        ts=time.perf_counter()
                        candidate=np.flatnonzero(direct & settings.local_active(cov,a))
                        if len(candidate):
                            if display is None:display=display_cache.get(image,rgb)
                            bad,invalid=root_gate(display,loc[candidate],u[candidate],a[candidate],mean[candidate],cov[candidate],local_texture_rms,gpu is not None)
                            direct[candidate[bad]]=False
                            local_gate_queries+=len(candidate);local_gate_invalid+=invalid
                            local_gate_blocked_roots+=int(bad.sum())
                        local_gate_seconds+=time.perf_counter()-ts
                        if cuda_local_refinement and len(candidate) and bad.any():
                            ids=candidate[bad]
                            if pyramid is None:rgb,pyramid=cache.get(image,need_pyramid=True)
                            try:
                                initial=root_leaves(loc[ids],a[ids],mean[ids],cov[ids])
                                refined_direct=refine(source_ids[ids],initial,loc[ids],u[ids],rgb,pyramid,display,settings,a[ids])
                                record_local(refined_direct)
                            except RuntimeError as exc:
                                cuda_local_stats['runtime_failures'].append(str(exc))
                    direct_faces+=int(direct.sum())
                    if rgb is not None and not direct.all() and pyramid is None:
                        rgb,pyramid=cache.get(image,need_pyramid=True)
                    counts=np.ones(len(t),np.int64);parts={}
                    def process(i):
                        nonlocal display,local_cpu_faces
                        if cuda_local_refinement:
                            batch=refined_direct if refined_geometry is None else refined_geometry
                            if batch is not None:
                                result=batch.fit(source_ids[i])
                                if result is not None:return i,*result
                            if refined_direct is not None and refined_geometry is not None:
                                result=refined_direct.fit(source_ids[i])
                                if result is not None:return i,*result
                        if gpu is not None:
                            result=gpu.fit(source_ids[i],settings,pyramid,const,a[i])
                            if result is not None:return i,*result
                        if local_enabled:
                            if rgb is not None and display is None:display=display_cache.get(image,rgb)
                            part=DirectionPartition(loc[i],settings,pyramid=pyramid,uv=u[i],constant=const,display=display)
                            local_cpu_faces+=1
                        else:
                            cls=WeightedLegacyPartition if experiment_direction=='balanced_only' else TrianglePartition
                            part=cls(loc[i],settings,pyramid=pyramid,uv=u[i],constant=const)
                        return i,part,part.run()
                    pending=np.flatnonzero(~direct);bulk=None;bulk_faces=None
                    if bulk_leaf_assembly and len(pending):
                        bulk=gpu.bulk_fit(source_ids[pending],settings,rgb is not None,const,a[pending])
                        if bulk is not None:
                            bulk_faces=pending[bulk.indices];counts[bulk_faces]=bulk.counts
                            rest=np.ones(len(pending),bool);rest[bulk.indices]=False;pending=pending[rest]
                            partitioned_faces+=bulk.roots;split_faces+=bulk.split_faces;splits+=bulk.splits
                            region_evaluations+=bulk.region_evaluations;directions+=bulk.directions_tested
                            area_limit_splits+=bulk.area_limit_splits;extent_limit_splits+=bulk.splits
                            extent_only_splits+=bulk.extent_only_splits;deferred_texture_regions+=bulk.deferred_texture_regions
                            certified_leaf_quadrature_count+=bulk.certified_leaf_quadrature_count
                            max_leaf_error=max(max_leaf_error,float(bulk.leaves.error.max()))
                    local_bulk=[]
                    if cuda_local_refinement and len(pending):
                        for batch in (refined_geometry,refined_direct):
                            if batch is None or not len(pending):continue
                            x=batch.bulk_fit(source_ids[pending])
                            if x is None:continue
                            faces=pending[x.indices];counts[faces]=x.counts
                            rest=np.ones(len(pending),bool);rest[x.indices]=False;pending=pending[rest]
                            local_bulk.append((faces,x))
                            part=x.part
                            partitioned_faces+=len(faces);split_faces+=int((x.counts>1).sum());splits+=part.splits
                            region_evaluations+=part.evaluations;directions+=part.directions_tested
                            stops+=part.numerical_stops
                            area_limit_splits+=part.area_limit_splits;area_only_splits+=part.area_only_splits
                            extent_limit_splits+=part.extent_limit_splits;extent_only_splits+=part.extent_only_splits
                            aspect_limit_splits+=part.aspect_limit_splits;aspect_only_splits+=part.aspect_only_splits
                            deferred_texture_regions+=part.deferred_texture_regions
                            certified_leaf_quadrature_count+=part.certified_leaf_quadrature_count
                            multi_cut_events+=part.multi_cut_events
                            local_splits+=part.local_texture_splits;local_only+=part.local_only_splits
                            guard_fallbacks+=part.guard_fallbacks
                            max_leaf_error=max(max_leaf_error,float(x.leaves.error.max()))
                    results=map(process,pending) if pool is None else pool.map(process,pending)
                    for i,part,leaves in results:
                        counts[i]=len(leaves);parts[int(i)]=leaves
                        partitioned_faces+=1;split_faces+=int(len(leaves)>1);splits+=part.splits
                        region_evaluations+=part.evaluations;directions+=part.directions_tested
                        stops+=part.numerical_stops
                        area_limit_splits+=part.area_limit_splits;area_only_splits+=part.area_only_splits
                        extent_limit_splits+=part.extent_limit_splits;extent_only_splits+=part.extent_only_splits
                        aspect_limit_splits+=part.aspect_limit_splits;aspect_only_splits+=part.aspect_only_splits
                        deferred_texture_regions+=part.deferred_texture_regions
                        certified_leaf_quadrature_count+=part.certified_leaf_quadrature_count
                        multi_cut_events+=part.multi_cut_events
                        weighted_calls+=getattr(part,'weighted_calls',0)
                        local_splits+=getattr(part,'local_texture_splits',0)
                        local_only+=getattr(part,'local_only_splits',0)
                        guard_fallbacks+=getattr(part,'guard_fallbacks',0)
                        max_leaf_error=max(max_leaf_error,float(leaves.error.max()) if gpu is not None and isinstance(leaves,LeafArrays)
                                           else max(r.error for r in leaves))
                    if direct.any():
                        # This is a conservative reported upper bound, not a
                        # texture-error measurement for the seven-tap fast path.
                        max_leaf_error=max(max_leaf_error,float(upper[direct].max()))
                    offsets=np.r_[0,np.cumsum(counts)]
                    ids=np.repeat(np.arange(len(t),dtype=np.int32),counts)
                    m=np.empty((len(ids),2));c=np.empty((len(ids),2,2));col=np.empty((len(ids),3));leaf=np.empty(len(ids))
                    dst=offsets[:-1][direct]
                    m[dst]=mean[direct];c[dst]=cov[direct];leaf[dst]=a[direct]
                    if cuda_direct_sampling and rgb is not None and len(dst)>=2048:
                        ts=time.perf_counter();col[dst]=cuda_direct_colors(u[direct],rgb)
                        cuda_direct_seconds+=time.perf_counter()-ts;cuda_direct_count+=len(dst)
                    else:col[dst]=_direct_colors(rgb,u[direct],const)
                    if bulk is not None:
                        bc=bulk.counts;bs=offsets[bulk_faces]
                        dst=np.repeat(bs,bc)+np.arange(int(bc.sum()))-np.repeat(np.cumsum(bc)-bc,bc)
                        m[dst]=bulk.leaves.centers;c[dst]=bulk.leaves.covariance
                        col[dst]=bulk.leaves.colors;leaf[dst]=bulk.leaves.area
                    for faces,x in local_bulk:
                        bc=x.counts;bs=offsets[faces]
                        dst=np.repeat(bs,bc)+np.arange(int(bc.sum()))-np.repeat(np.cumsum(bc)-bc,bc)
                        m[dst]=x.leaves.centers;c[dst]=x.leaves.covariance
                        col[dst]=x.leaves.colors;leaf[dst]=x.leaves.area
                    for i,leaves in parts.items():
                        sl=slice(offsets[i],offsets[i+1])
                        if gpu is not None and isinstance(leaves,LeafArrays):
                            m[sl]=leaves.centers;c[sl]=leaves.covariance;col[sl]=leaves.colors;leaf[sl]=leaves.area
                        else:
                            m[sl]=[r.center for r in leaves];c[sl]=[r.covariance for r in leaves]
                            col[sl]=[r.color for r in leaves];leaf[sl]=[r.area for r in leaves]
                    max_leaf_area=max(max_leaf_area,float(leaf.max()))
                    ext=extent_area(c)
                    max_leaf_extent=max(max_leaf_extent,float(ext.max()))
                    max_extent_reference_ratio=max(max_extent_reference_ratio,float(ext.max())/settings.extent_reference_squared)
                    if max_leaf_aspect_ratio is not None:
                        aspect=tangent_aspect_ratio(c)
                        max_leaf_aspect=max(max_leaf_aspect,float(aspect.max()))
                        over=aspect>max_leaf_aspect_ratio
                        aspect_over_count+=int(over.sum())
                        aspect_over_above_floor+=int((over&(ext>aspect_min_extent_ratio*scale_squared)).sum())
                    if pack_buffer is not None:
                        pack_buffer.append(source_ids[ids],m,c,col,leaf)
                    else:
                        rows,bary,boundary,nf=_pack(t,loc,basis,norm,a,ids,m,c,col,leaf,sigma_multiplier,opacity)
                        for stream,array in zip(streams,(rows,source_ids[ids],np.asarray(bary,np.float64),np.asarray(boundary,np.bool_)),strict=True):
                            if buffered_writes:
                                stream.write(memoryview(np.ascontiguousarray(array)).cast('B'))
                            else:array.tofile(stream)
                        frozen+=nf
                    count+=len(ids);max_points=max(max_points,int(counts.max()))
                if pyramid is not None:
                    tex_query_count+=pyramid.queries-q0
                    tex_fallback_count+=pyramid.fallback_queries-f0
                if index%100==0 or index+1==len(groups):
                    print(f'Partitioned {last:,}/{len(tri):,} faces; {count:,} Gaussians, {splits:,} splits',flush=True)
            if pack_buffer is not None:
                pack_buffer.flush()
                if pack_buffer.total!=count:raise ArithmeticError('CUDA pack output count mismatch')
                frozen+=pack_buffer.frozen
        partition_s=time.perf_counter()-tick
        if count!=sampled_faces+splits:
            raise ArithmeticError('Every retained face must have exactly one root plus one leaf per split')
        if not count:
            raise ValueError('No Gaussians: all source faces were removed by the minimum area cutoff')
        tick=time.perf_counter()
        metadata=stage/'surface_metadata'
        ply=_write_ply_header(stage/'model.ply',count)
        faces=open_memmap(metadata/'face.npy',mode='w+',dtype=np.int32,shape=(count,))
        bary=open_memmap(metadata/'barycentric.npy',mode='w+',dtype=np.float64,shape=(count,2))
        boundary=open_memmap(metadata/'boundary.npy',mode='w+',dtype=np.bool_,shape=(count,))
        specs=[(DTYPE,(count,)),(np.int32,(count,)),(np.float64,(count,2)),(np.bool_,(count,))]
        for path,(dtype,shape),dest in zip(paths,specs,(ply,faces,bary,boundary),strict=True):
            data=np.memmap(path,dtype=dtype,mode='r',shape=shape)
            for i in range(0,count,CHUNK):
                dest[i:i+CHUNK]=data[i:i+CHUNK]
            dest.flush();del data
        del dest,ply,faces,bary,boundary
        model_hash=digest(stage/'model.ply')
        if digest(source)!=source_hash:raise ValueError('Source changed during initialization')
        pack_s=time.perf_counter()-tick
        common=dict(status='complete',method=METHOD,source=str(source),model='model.ply',
                    gaussians=count,model_sha256=model_hash,surface_area_world_units_squared=surface_area)
        if initializer_profile is not None:
            common.update(initializer_version=initializer_profile['version'],device=initializer_profile['device'],
                          requested_device=initializer_profile['requested_device'],initializer_profile=dict(initializer_profile))
        source_dir=Path(__file__).resolve().parent
        implementation={name:digest(source_dir/name) for name in (
            'texture_partition_initialization.py','texture_partition.py','texture_pyramid.py','texture_native.py','texture_partition_native.cpp','io.py','color.py','mesh_geometry.py','blend.py')}
        if gpu is not None:
            implementation.update({name:digest(source_dir/name) for name in ('texture_cuda.py','texture_partition_cuda.cu')})
        if cuda_texture_queries:
            implementation.update({name:digest(source_dir/name) for name in ('texture_query_cuda.py','texture_query_cuda.cu')})
        if cuda_frames_pack:
            implementation.update({name:digest(source_dir/name) for name in ('texture_pack_cuda.py','texture_pack_cuda.cu')})
        if initializer_profile is not None:
            implementation['texture_partition_v1.py']=digest(source_dir/'texture_partition_v1.py')
            if initializer_profile.get('version')=='texmesh2gs_covariance_exact_v1_20261207':
                implementation['texture_partition_covariance.py']=digest(source_dir/'texture_partition_covariance.py')
        implementation.update({name:digest(source_dir/name) for name in ('weighted_integration.py','local_partition.py','direction.py','local_cuda.py')})
        report=dict(common,source_sha256=source_hash,source_geometry=geometry,triangles=len(tri),
                    direction_experiment=experiment_direction,local_texture_rms=local_texture_rms,
                    local_texture_min_extent_ratio=local_texture_min_extent_ratio if local_enabled else None,
                    local_aspect_guard=local_aspect_guard if local_enabled else None,
                    weighted_legacy_calls=weighted_calls,local_texture_splits=local_splits,local_only_splits=local_only,
                    direction_guard_fallbacks=guard_fallbacks,local_gate_queries=local_gate_queries,
                    local_gate_invalid=local_gate_invalid,local_gate_blocked_roots=local_gate_blocked_roots,
                    local_cpu_faces=local_cpu_faces,local_gate_seconds=local_gate_seconds,
                    display_pyramid_builds=display_cache.builds if display_cache else 0,
                    cuda_local_refinement=cuda_local_refinement,cuda_local_statistics=cuda_local_stats if cuda_local_refinement else None,
                    initializer_sources=implementation,texture_query='sum pyramid with lazy row-prefix integrals; exact level-zero boundary clipping and bounded quadrature fallback',
                    zero_sample_faces=len(tri)-sampled_faces,maximum_samples_on_one_face=max_points,
                    sampled_faces=sampled_faces,retained_surface_area_world_units_squared=surface_area-skipped_surface_area,
                    skipped_surface_area_world_units_squared=skipped_surface_area,
                    min_face_area_ratio=min_face_area_ratio,normalization_alpha=normalization_alpha,
                    face_sampling_mode=face_sampling_mode,
                    face_sampling_seed=face_sampling_seed,
                    face_sampling_rng='splitmix64_face_id_v1',
                    face_sampling_policy=('all valid faces' if refs is None else
                        'retain original face iff area >= min_face_area_ratio * mixed_reference_scale_squared'
                        if face_sampling_mode=='hard' else
                        'retain original face with probability min(1, area / (min_face_area_ratio * mixed_reference_scale_squared)); no scale compensation'),
                    below_threshold_faces=below_threshold_faces,
                    retained_below_threshold_faces=retained_below_threshold_faces,
                    expected_retained_below_threshold_faces=expected_retained_below_threshold_faces,
                    below_threshold_surface_area_world_units_squared=below_threshold_area,
                    retained_below_threshold_surface_area_world_units_squared=retained_below_threshold_area,
                    group_reference_scale_squared=None if refs is None else refs.tolist(),
                    mean_area_spacing_world_units=math.sqrt(surface_area/count),target_spacing_world_units=None,
                    sigma_factor=sigma_multiplier,opacity=opacity,
                    split_policy='stop when error and area limits, optional extent limit and optional aspect limit above extent floor are satisfied; no point-count cap',
                    extent_normalization_alpha=extent_normalization_alpha,
                    extent_reference_scale_squared=None if extent_refs is None else extent_refs.tolist(),
                    observed_max_leaf_extent_reference_ratio=max_extent_reference_ratio,
                    max_leaf_aspect_ratio=max_leaf_aspect_ratio,aspect_min_extent_ratio=aspect_min_extent_ratio,
                    observed_max_leaf_aspect_ratio=None if max_leaf_aspect_ratio is None else max_leaf_aspect,
                    aspect_over_count=aspect_over_count,aspect_over_above_floor=aspect_over_above_floor,
                    aspect_limit_splits=aspect_limit_splits,aspect_only_splits=aspect_only_splits,
                    defer_forced_texture=defer_forced_texture,deferred_texture_regions=deferred_texture_regions,
                    native_texture=native_texture,native_geometry=native_geometry,partition_workers=partition_workers,
                    cuda_geometry=cuda_geometry,cuda_leaf_colors=cuda_leaf_colors,cuda_texture_queries=cuda_texture_queries,
                    cuda_pyramid=cuda_pyramid,bulk_leaf_assembly=bulk_leaf_assembly,buffered_writes=buffered_writes,
                    cuda_direct_sampling=cuda_direct_sampling,cuda_direct_seconds=cuda_direct_seconds,cuda_direct_count=cuda_direct_count,
                    cuda_frames_pack=cuda_frames_pack,frame_pack_statistics=None if frame_cache is None else frame_cache.report(),
                    cuda_statistics=None if gpu is None else gpu.report(),
                    certified_leaf_quadrature=certified_leaf_quadrature,certified_leaf_quadrature_count=certified_leaf_quadrature_count,
                    geometry_multi_cut=geometry_multi_cut,multi_cut_events=multi_cut_events,
                    only_split_counters='conservative lower bound with deferred texture; exact otherwise',
                    extent_aware_area_limit=extent_aware_area_limit,
                    observed_max_leaf_extent_area_world_units_squared=max_leaf_extent,
                    observed_max_leaf_extent_area_ratio=max_leaf_extent/scale_squared,
                    extent_limit_splits=extent_limit_splits,extent_only_splits=extent_only_splits,
                    max_leaf_area_ratio=max_leaf_area_ratio,
                    max_leaf_area_world_units_squared=(None if max_leaf_area_ratio is None else max_leaf_area_ratio*scale_squared),
                    observed_max_leaf_area_world_units_squared=max_leaf_area,
                    observed_max_leaf_area_ratio=max_leaf_area/scale_squared,
                    area_limit_splits=area_limit_splits,area_only_splits=area_only_splits,
                    split_threshold=split_threshold,geometry_weight=geometry_weight,texture_weight=texture_weight,
                    scene_scale_squared=scale_squared,base_gaussians=sampled_faces,splits=splits,
                    split_faces=split_faces,fast_path_faces=direct_faces,partitioned_faces=partitioned_faces,
                    region_evaluations=region_evaluations,directions_tested=directions,numerical_stops=stops,
                    max_leaf_error_or_conservative_upper_bound=max_leaf_error,
                    texture_pyramid_builds=cache.builds,texture_queries=tex_query_count,texture_quadrature_fallbacks=tex_fallback_count,
                    boundary_level=boundary_level,
                    small_face_color='seven-point in-face linear-RGB quadrature on certified no-split faces',
                    normal_scale='1e-7 * minor tangent; frozen rows use 2% thickness',
                    frozen_thickness_adjustments=frozen,
                    timings_seconds=dict(geometry_extract_and_cache=geometry_s,partition_texture_and_spool=partition_s,
                                         finalize_and_hash=pack_s,total=time.perf_counter()-start))
        initial=dict(common,input_sha256=source_hash,source_bounds=geometry['source_bounds'],
                     visibility={'mode':'auto','max_gap':.007},
                     surface_metadata={'directory':'surface_metadata'},
                     area_sampling_report='area_sampling_report.json',training=False)
        for name,data in [('area_sampling_report.json',report),('initialization_report.json',initial),('texture_partition_report.json',report)]:
            (stage/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')
        stage.rename(output)
    return report
