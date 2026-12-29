"""Derived numbers quoted in docs/report/text: development designs, tag final.

The overestimate of the M06 product also reads the nsys summaries of work/runs/nsys_def."""
import csv, json, pandas as pd
D=['ispd18_test5','ispd19_test9','ispd19_test9_metal5']
c=pd.read_csv('work/runs/final/comparison.csv').set_index(['design','init','router'])
def m(d,i,r,k): return json.load(open(f'work/runs/final/{d}/{i}/{r}/{k}_1/metrics.json'))
for d in D:
    for r in ['ss','full']:
        x=m(d,'weak',r,'trace'); f={float(k):v for k,v in x['m04'].items()}
        fs=x['m06']['f_sweep']
        try: print(d,r,'f_sweep %.3f'%fs,'F10',f[0.1],'product10 %.3f'%(fs*f[0.1]),'F25 product %.3f'%(fs*f[0.25]),'amdahl limit %.2f'%(1/(1-fs)))
        except Exception as e: print(e, f)
    for i in ['weak','z']:
        print(d,i,'J mean',{r:round(m(d,i,r,'trace')['m13']['mean'],2) for r in ['ss','ss_sr','full']}, 'ms/attach',{r:round(1000*c.loc[(d,i,r),'rr_s_median']/c.loc[(d,i,r),'attachments'],4) for r in ['gamer','ss','full']})
    w=lambda r,k:c.loc[(d,'weak',r),k]
    print(d,'full-ss',{k:round(w('full',k)-w('ss',k),2) for k in ['maze_s_mean','ripup_s_mean','boundary_s_mean','batching_s_mean','rr_s_mean']},'ripup share',round(w('full','ripup_s_mean')/w('full','rr_s_mean'),3),'anbe+batching',round((w('full','boundary_s_mean')+w('full','batching_s_mean'))/w('full','rr_s_mean'),3),'maze',round(w('full','maze_s_mean')/w('full','rr_s_mean'),3),'attach ratio',round(w('full','attachments')/w('ss','attachments'),3))
for d in D:  # f_maze (timed) x sweep share of the steps (trace), against the GPU wait nsys measured
    wait=sum(float(r['Total Time (ns)']) for r in csv.DictReader(open(f'work/runs/nsys_def/{d}.full_cuda_api_sum.csv')) if r['Name']=='cudaDeviceSynchronize')/1e9
    wait/=json.load(open(f'work/runs/nsys_def/{d}.full.out/summary.json'))['rr_s']
    f=m(d,'weak','full','timed')['m06']['f_maze']; s=m(d,'weak','full','trace')['m06']['sweep_share_of_steps']
    print(d,'product %.3f, GPU wait estimate %.3f, over by %.1f%%'%(f*s,wait*s,100*(f/wait-1)))
