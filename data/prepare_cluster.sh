#!/usr/bin/env bash
set -Eeuo pipefail
cd "${1:-.}"
[[ -f container_usage.tar.gz && -f machine_usage.tar.gz && -f container_meta.csv && -f machine_meta.csv ]] || { echo 'Run from the data directory'; exit 1; }
mkdir -p prepared
exec > >(tee -a prepared/pipeline.log) 2>&1
stage() {
  local name=$1; shift
  if [[ -f prepared/$name.done ]]; then echo "Skipping $name"; return; fi
  for attempt in 1 2 3; do
    echo "$(date) $name attempt $attempt"
    if "$@"; then touch "prepared/$name.done"; sleep 30; return; fi
    echo "Failed $name"; sleep $((attempt*60))
  done
  return 1
}
containers() {
  LC_ALL=C tar -xOzf container_usage.tar.gz container_usage.csv | LC_ALL=C awk -F, '
  function num(x) {return x ~ /^[0-9]+([.][0-9]+)?$/}
  NF==11 && $1!="" && $2!="" && num($3) {
    h=int($3/3600); if (!(h==161||h==162||h==167||h==168||h==179||h==180||h==185||h==186)) next
    k=h SUBSEP $1 SUBSEP $2; n[k]++
    if(num($4)&&$4<=100){cpu[k]+=$4; nc[k]++}
    if(num($5)&&$5<=100){mem[k]+=$5; nm[k]++}
    if(num($6)&&num($7)&&$7<=100&&num($8)){v[k]++; cpi[k]+=$6; bw[k]+=$7; mpki[k]+=$8}
  }
  END {print "hour,container_id,machine_id,rows,counter_rows,cpu_rows,mem_rows,cpu,mem,cpi,bw,mpki"; for(k in n){split(k,a,SUBSEP); printf "%s,%s,%s,%d,%d,%d,%d,%s,%s,%s,%s,%s\n",a[1],a[2],a[3],n[k],v[k],nc[k],nm[k],nc[k]?cpu[k]/nc[k]:"",nm[k]?mem[k]/nm[k]:"",v[k]?cpi[k]/v[k]:"",v[k]?bw[k]/v[k]:"",v[k]?mpki[k]/v[k]:""}}' > prepared/containers.csv.tmp && mv prepared/containers.csv.tmp prepared/containers.csv
}
machines() {
  LC_ALL=C tar -xOzf machine_usage.tar.gz machine_usage.csv | LC_ALL=C awk -F, '
  function num(x){return x ~ /^[0-9]+([.][0-9]+)?$/}
  NF==9 && num($2){h=int($2/3600); if(h<154||h>191)next; k=h SUBSEP $1;n[k]++; if(num($3)&&$3<=100){cpu[k]+=$3;nc[k]++} if(num($4)&&$4<=100){mem[k]+=$4;nm[k]++} if(num($5)&&$5<=100&&num($6)){v[k]++;bw[k]+=$5;mpki[k]+=$6}}
  END{print "hour,machine_id,rows,counter_rows,cpu,mem,bw,mpki";for(k in n){split(k,a,SUBSEP);printf "%s,%s,%d,%d,%s,%s,%s,%s\n",a[1],a[2],n[k],v[k],nc[k]?cpu[k]/nc[k]:"",nm[k]?mem[k]/nm[k]:"",v[k]?bw[k]/v[k]:"",v[k]?mpki[k]/v[k]:""}}' > prepared/machines.csv.tmp && mv prepared/machines.csv.tmp prepared/machines.csv
}
join_data() {
python - <<'PY'
import pandas as pd
from pathlib import Path
p=Path('prepared')
c=pd.read_csv(p/'containers.csv'); m=pd.read_csv(p/'machines.csv')
cm=pd.read_csv('container_meta.csv',header=None,names=['container_id','machine_id','timestamp','app','status','cpu_request','cpu_limit','mem_request'])
mm=pd.read_csv('machine_meta.csv',header=None,names=['machine_id','timestamp','fd1','fd2','capacity','mem_capacity','status'])
def snap(df,key,t):
    return df[df.timestamp<=t].sort_values('timestamp',kind='stable').drop_duplicates(key,keep='last')
reports=[]
for h in [162,168,180,186]:
    cs=snap(cm,'container_id',h*3600); cs=cs[cs.status=='started'].copy()
    ms=snap(mm,'machine_id',h*3600); ms=ms[ms.status=='USING'].copy()
    cs=cs[cs.machine_id.isin(ms.machine_id)].copy(); cs['cpu_cores']=cs.cpu_request/100
    past=c[c.hour==h-1].drop(columns='hour'); future=c[c.hour==h].drop(columns='hour')
    joined=cs.merge(past,on=['container_id','machine_id'],how='left',validate='one_to_one')
    eligible=joined[joined.counter_rows.ge(10)&joined.cpu.notna()].copy()
    eligible.to_csv(p/f'workloads_{h}.csv',index=False); ms.to_csv(p/f'hosts_{h}.csv',index=False)
    ev=eligible[['container_id','machine_id']].merge(future,on=['container_id','machine_id'],how='left',validate='one_to_one')
    ev.to_csv(p/f'evaluation_{h}.csv',index=False)
    joined.to_csv(p/f'snapshot_{h}.csv',index=False)
    reports.append(dict(hour=h,active=len(cs),profiled=len(eligible),coverage=len(eligible)/max(1,len(cs)),hosts=len(ms),requested_cores=cs.cpu_cores.sum(),profiled_cores=eligible.cpu_cores.sum()))
    eligible[['cpu','mem','cpi','bw','mpki']].corr(method='spearman').to_csv(p/f'correlation_{h}.csv')
pd.DataFrame(reports).to_csv(p/'summary.csv',index=False)
m[['cpu','mem','bw','mpki']].corr(method='spearman').to_csv(p/'machine_correlation.csv')
print(pd.DataFrame(reports).to_string(index=False))
PY
}
stage containers containers
stage machines machines
stage joins join_data
echo "$(date) COMPLETE"
