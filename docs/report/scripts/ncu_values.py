"""L2 hit rate and DRAM bandwidth of the sweep kernel in the ncu reports: totals over all its launches."""
import csv, json, subprocess, sys
import collections
DEV=['ispd18_test5','ispd19_test9','ispd19_test9_metal5']
out={}
for d in sys.argv[1:] or DEV:
    assert d in DEV, f'{d} is not a development design'
    text=subprocess.run(['/usr/local/cuda/bin/ncu','-i',f'work/runs/final/ncu/{d}.ncu-rep','--page','raw','--csv','--print-units','base'],capture_output=True,text=True,check=True).stdout
    rows=list(csv.DictReader(text.splitlines()))
    units=rows[0]; print('units',{k:units[k] for k in ('gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_sector_hit_rate.pct','lts__t_sectors.sum')})
    rows=rows[1:]; print(d,collections.Counter(r['Kernel Name'] for r in rows))
    k=[r for r in rows if r['Kernel Name'].count('sweepKernel')]
    f=lambda r,n: float(r[n].replace(',',''))
    T=sum(f(r,'gpu__time_duration.sum') for r in k)  # ns
    S=sum(f(r,'lts__t_sectors.sum') for r in k)
    hit=sum(f(r,'lts__t_sectors.sum')*f(r,'lts__t_sector_hit_rate.pct') for r in k)/S/100
    rd,wr=(sum(f(r,f'dram__bytes_{x}.sum') for r in k)/T for x in ('read','write'))  # bytes/ns = GB/s
    hs=sorted(f(r,'lts__t_sector_hit_rate.pct') for r in k)
    print(d,'launches',len(k),'ms',T/1e6,'hit',hit,'range',hs[0],hs[-1],'read',rd,'write',wr,'one row rate',f(k[0],'dram__bytes_read.sum.per_second')/1e9, f(k[0],'dram__bytes_read.sum')/f(k[0],'gpu__time_duration.sum'))
    out[d]={'l2_hit_rate':round(hit,4),'dram_read_GBps':round(rd,1),'dram_write_GBps':round(wr,1)}
print(json.dumps(out,indent=2))
