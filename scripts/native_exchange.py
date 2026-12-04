#!/usr/bin/env python3
"""MACA runtime copies using independent streams and NUMA-placed registered RAM."""
import argparse
import ctypes as C
import os,json,time,statistics,pathlib
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--numa-map',required=True,help='Verified host NUMA node per GPU, comma-separated')
p.add_argument('--expected-gpus',type=int,default=8)
p.add_argument('--pairs',default='0:1',help='Comma-separated source:target GPU pairs for simultaneous bidirectional tests; empty skips')
p.add_argument('--mib',type=int,default=512)
p.add_argument('--iterations',type=int,default=30)
p.add_argument('--samples',type=int,default=5)
p.add_argument('--runtime-lib',default='/opt/maca/lib/libmcruntime.so')
args=p.parse_args()
if not (1 <= args.expected_gpus <= 8 and 16 <= args.mib <= 512 and 1 <= args.iterations <= 1000 and 1 <= args.samples <= 20):p.error('Bounds: GPUs 1..8, MiB 16..512, iterations 1..1000, samples 1..20')
try:
 nodes=[int(v) for v in args.numa_map.split(',')]
 pairs=[tuple(int(v) for v in pair.split(':')) for pair in args.pairs.split(',') if pair]
 if len(nodes)!=args.expected_gpus or any(n<0 for n in nodes):raise ValueError('NUMA map count/nonnegative node IDs')
 if any(len(pair)!=2 or pair[0]==pair[1] or any(i<0 or i>=args.expected_gpus for i in pair) for pair in pairs):raise ValueError('pair GPU indices')
except ValueError as e:p.error(str(e))
import torch
if torch.cuda.device_count()!=args.expected_gpus:raise RuntimeError('Visible GPU count differs from --expected-gpus')
N=args.mib*1024*1024;ITER=args.iterations;SAMPLES=args.samples;torch.set_num_threads(1);orig=os.sched_getaffinity(0)
mc=C.CDLL(args.runtime_lib);nu=C.CDLL('libnuma.so.1',use_errno=True)
for name,argtypes in {'mcSetDevice':[C.c_int],'mcMemcpyPeerAsync':[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_size_t,C.c_void_p],'mcMemcpyAsync':[C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_void_p],'mcStreamCreateWithFlags':[C.POINTER(C.c_void_p),C.c_uint],'mcStreamDestroy':[C.c_void_p],'mcDeviceEnablePeerAccess':[C.c_int,C.c_uint],'mcHostRegister':[C.c_void_p,C.c_size_t,C.c_uint],'mcHostUnregister':[C.c_void_p]}.items():getattr(mc,name).argtypes=argtypes;getattr(mc,name).restype=C.c_int
mc.mcGetErrorString.argtypes=[C.c_int];mc.mcGetErrorString.restype=C.c_char_p
nu.numa_alloc_onnode.argtypes=[C.c_size_t,C.c_int];nu.numa_alloc_onnode.restype=C.c_void_p;nu.numa_free.argtypes=[C.c_void_p,C.c_size_t]
nu.numa_move_pages.argtypes=[C.c_int,C.c_ulong,C.POINTER(C.c_void_p),C.POINTER(C.c_int),C.POINTER(C.c_int),C.c_int];nu.numa_move_pages.restype=C.c_int

def call(name,*args):
 r=getattr(mc,name)(*args)
 if r:raise RuntimeError(name+': '+mc.mcGetErrorString(r).decode())
def stream(dev):
 call('mcSetDevice',dev);s=C.c_void_p();call('mcStreamCreateWithFlags',C.byref(s),1);return s

def bind(node):
 cpus=set()
 for x in pathlib.Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip().split(','):
  a,_,b=x.partition('-');cpus.update(range(int(a),int(b or a)+1))
 os.sched_setaffinity(0,cpus&orig)

def measure(fn,devs,mul):
 def sync():
  for d in devs:torch.cuda.synchronize(d)
 for _ in range(3):fn()
 sync();vs=[]
 for _ in range(SAMPLES):
  sync();t=time.perf_counter()
  for _ in range(ITER):fn()
  sync();vs.append(N*ITER*mul/(time.perf_counter()-t)/1e9)
 return {'samples_GBps':vs,'median_GBps':statistics.median(vs),'min_GBps':min(vs),'max_GBps':max(vs)}
out={'parameters':vars(args),'bytes_per_copy':N,'iterations':ITER,'samples':SAMPLES,'runtime':'libmcruntime mcMemcpyPeerAsync/mcMemcpyAsync','results':[]}
for a,b in pairs:
 for d,p in [(a,b),(b,a)]:
  call('mcSetDevice',d);r=mc.mcDeviceEnablePeerAccess(p,0)
  if r and b'already' not in mc.mcGetErrorString(r).lower():raise RuntimeError(mc.mcGetErrorString(r).decode())
 x=torch.full((N,),17,dtype=torch.uint8,device=f'cuda:{a}');y=torch.full((N,),23,dtype=torch.uint8,device=f'cuda:{b}');rx=torch.empty_like(x);ry=torch.empty_like(y);sa=stream(a);sb=stream(b)
 def both():
  call('mcSetDevice',a);call('mcMemcpyPeerAsync',ry.data_ptr(),b,x.data_ptr(),a,N,sa)
  call('mcSetDevice',b);call('mcMemcpyPeerAsync',rx.data_ptr(),a,y.data_ptr(),b,N,sb)
 r=measure(both,[a,b],2);assert int(rx[0])==int(rx[-1])==23 and int(ry[0])==int(ry[-1])==17
 out['results'].append({'operation':'native_bidirectional_pair_sum','pair':[a,b],**r});call('mcSetDevice',a);call('mcStreamDestroy',sa);call('mcSetDevice',b);call('mcStreamDestroy',sb);del x,y,rx,ry
hosts=[];devs=[];streams=[];places=[]
for i,node in enumerate(nodes):
 bind(node);ptr=nu.numa_alloc_onnode(N,node)
 if not ptr:raise MemoryError('NUMA host allocation failed')
 C.memset(ptr,17,N);call('mcSetDevice',i);call('mcHostRegister',ptr,N,0);hosts.append(ptr);devs.append(torch.ones(N,dtype=torch.uint8,device=f'cuda:{i}'));streams.append(stream(i))
 ps=(C.c_void_p*4)(*[ptr+z for z in [0,N//4,N//2,N-4096]]);st=(C.c_int*4)();rc=nu.numa_move_pages(0,4,ps,None,st,0);places.append({'gpu':i,'requested_node':node,'query_return':rc,'errno':C.get_errno() if rc else 0,'sample_page_nodes':list(st),'cpu_affinity':sorted(os.sched_getaffinity(0))})
os.sched_setaffinity(0,orig);out['host_placement']=places
for direction,kind in [('H2D',1),('D2H',2)]:
 if kind==2:
  for p in hosts:C.memset(p,0,N)
 def move(i):
  call('mcSetDevice',i)
  if kind==1:call('mcMemcpyAsync',devs[i].data_ptr(),hosts[i],N,kind,streams[i])
  else:call('mcMemcpyAsync',hosts[i],devs[i].data_ptr(),N,kind,streams[i])
 for i in range(args.expected_gpus):
  r=measure(lambda:move(i),[i],1);out['results'].append({'operation':'native_registered_host_copy','gpu':i,'direction':direction,**r})
 def allmove():
  for i in range(args.expected_gpus):move(i)
 r=measure(allmove,list(range(args.expected_gpus)),args.expected_gpus)
 for i in range(args.expected_gpus):assert C.c_ubyte.from_address(hosts[i]).value==C.c_ubyte.from_address(hosts[i]+N-1).value==int(devs[i][0])==int(devs[i][-1])==17
 out['results'].append({'operation':'native_aggregate_registered_host_copy','gpus':args.expected_gpus,'direction':direction,**r})
for i,p in enumerate(hosts):call('mcSetDevice',i);call('mcStreamDestroy',streams[i]);call('mcHostUnregister',p);nu.numa_free(p,N)
print(json.dumps(out))
