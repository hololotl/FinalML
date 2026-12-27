"""Read-only snapshot comparison. No changes to the demand pipeline or database.

One shift = one courier place, not one CSV/DB row. Changes beyond exact
interval matches are structural correspondences, not an edit-history audit.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REGISTRY = json.loads((ROOT / 'business_reports_registry.json').read_text())
RAW = list(csv.DictReader((OUT / 'local_db_slots.csv').open()))
NAMES = {r['location_id']: r['location_name'] for r in RAW}
OUTSIDE = {r['location_id']: r['outside_mkad'] == 't' for r in RAW}

def minutes(value):
    h, m = map(int, value.split(':')[:2])
    return h * 60 + m

def fmt(interval):
    a,b=interval
    return f'{a//60:02}:{a%60:02}–{b//60:02}:{b%60:02}'

def read_plan(entry):
    p = ROOT / entry['local_report']
    assert hashlib.sha256(p.read_bytes()).hexdigest() == entry['local_file_sha256']
    result = defaultdict(Counter)
    for r in csv.DictReader(p.open()):
        loc = r['ID ресторана']
        NAMES.setdefault(loc, r['Название ресторана'])
        key = loc, r['Дата'], r['Тип транспорта']
        interval = minutes(r['Начало смены']), minutes(r['Конец смены'])
        result[key][interval] += int(r['Слотов создать'])
    return result

def read_actual(start, finish):
    result=defaultdict(Counter)
    rows=[r for r in RAW if start<=r['day_msk'][:10]<=finish]
    for r in rows:
        assert r['start_msk'][:10] == r['day_msk'][:10]
        midnight=int(r['day_start_time'])
        assert (int(r['start_time'])-midnight)%60000==0
        assert (int(r['finish_time'])-midnight)%60000==0
        interval=((int(r['start_time'])-midnight)//60000,(int(r['finish_time'])-midnight)//60000)
        assert 0<=interval[0]<interval[1]<=1440, r
        for vehicle,col in [('auto','car_courier_demand'),('bike','foot_bicycle_courier_demand')]:
            count=int(r[col] or 0)
            assert count>=0
            if count: result[(r['location_id'],r['day_msk'][:10],vehicle)][interval]+=count
    return result,rows

def expand(counter):
    return [interval for interval,n in sorted(counter.items()) for _ in range(n) if n>0]

def coverage(counter):
    a=np.zeros(1440,dtype=int)
    for (s,f),n in counter.items(): a[s:f]+=n
    return a

def chain_paths(parts,target):
    """All exact contiguous tilings of one interval by >=2 residual intervals."""
    starts=defaultdict(list)
    for (s,f),n in parts.items():
        if n>0 and target[0]<=s<f<=target[1]:starts[s].append((s,f))
    paths=[]
    def walk(at,path):
        if at==target[1]:
            if len(path)>1:paths.append(tuple(path))
            return
        for interval in sorted(starts[at]):walk(interval[1],path+[interval])
    walk(target[0],[])
    return paths

def structural_operations(old,new):
    # Exact places have already been cancelled. Allocate merge/split evidence
    # jointly so the same old/new place cannot be consumed twice.
    ops=[]
    for target,n in sorted(new.items()):
        if n>0:
            for path in chain_paths(old,target):ops.append(('merge',path,(target,)))
    for target,n in sorted(old.items()):
        if n>0:
            for path in chain_paths(new,target):ops.append(('split',(target,),path))
    if not ops:return []
    resources=[('old',k) for k,n in sorted(old.items()) if n>0]+[('new',k) for k,n in sorted(new.items()) if n>0]
    indices={k:i for i,k in enumerate(resources)}
    matrix=np.zeros((len(resources),len(ops)))
    upper=np.array([(old if side=='old' else new)[key] for side,key in resources])
    for j,(_,left,right) in enumerate(ops):
        for k in left:matrix[indices['old',k],j]+=1
        for k in right:matrix[indices['new',k],j]+=1
    cost=-np.array([len(left)+len(right)+(sum(f-s for s,f in left)/1440)/(sum(upper)+1)
                    for _,left,right in ops])
    solution=milp(cost,integrality=np.ones(len(ops)),bounds=Bounds(0,max(upper)),
                  constraints=LinearConstraint(matrix,0,upper),options={'time_limit':5,'mip_rel_gap':0})
    assert solution.success, solution.message
    amounts=np.rint(solution.x).astype(int)
    assert np.all(matrix@amounts<=upper)
    return [(kind,left,right,int(n)) for (kind,left,right),n in zip(ops,amounts) if n]

EVENTS=[]
def add_event(week,key,kind,left,right,n=1,**extra):
    loc,date,v=key
    EVENTS.append({'week':week,'location_id':loc,'location_name':NAMES.get(loc,loc),
                   'outside_mkad':OUTSIDE.get(loc,False),'date':date,'vehicle':v,
                   'category':kind,'operations':n,'old_shifts':len(left)*n,'new_shifts':len(right)*n,
                   'before':' + '.join(map(fmt,left)), 'after':' + '.join(map(fmt,right)),
                   'old_hours':sum(f-s for s,f in left)*n/60,
                   'new_hours':sum(f-s for s,f in right)*n/60,**extra})

def classify(week,key,source,target):
    old,new=source.copy(),target.copy()
    for interval,n in sorted((old&new).items()):
        add_event(week,key,'unchanged',[interval],[interval],n)
        old[interval]-=n;new[interval]-=n
    for kind,left,right,n in structural_operations(old,new):
        add_event(week,key,kind,left,right,n)
        for interval in left:old[interval]-=n
        for interval in right:new[interval]-=n
    left,right=expand(old),expand(new)
    used_l,used_r=set(),set()
    if left and right:
        score=np.zeros((len(left),len(right)))
        for i,(a,b) in enumerate(left):
            for j,(c,d) in enumerate(right):
                overlap=max(min(b,d)-max(a,c),0)
                union=max(b,d)-min(a,c)
                if overlap and overlap/union>=0.5:
                    score[i,j]=overlap+(1-abs((b-a)-(d-c))/1440)*0.001
        ix,jx=linear_sum_assignment(score,maximize=True)
        for i,j in zip(ix,jx):
            if score[i,j]<=0:continue
            a,b=left[i];c,d=right[j]
            if (c<=a and b<=d):kind='extended'
            elif (a<=c and d<=b):kind='shortened'
            elif b-a==d-c:kind='shifted_same_duration'
            else:kind='moved_and_resized'
            add_event(week,key,kind,[left[i]],[right[j]],
                      start_delta_minutes=c-a,finish_delta_minutes=d-b)
            used_l.add(i);used_r.add(j)
    for i,interval in enumerate(left):
        if i not in used_l:add_event(week,key,'removed_unmatched',[interval],[])
    for j,interval in enumerate(right):
        if j not in used_r:add_event(week,key,'added_unmatched',[],[interval])

def length_stats(groups):
    lens=[f-s for c in groups.values() for s,f in expand(c)]
    return {'shifts':len(lens),'courier_hours':sum(lens)/60,
            'under4':sum(x<240 for x in lens),'up_to1':sum(x<=60 for x in lens),
            '4_to_under8':sum(240<=x<480 for x in lens),
            '10_to14':sum(600<=x<=840 for x in lens),'12_to14':sum(720<=x<=840 for x in lens),
            'over14':sum(x>840 for x in lens),'mean_hours':float(np.mean(lens)/60) if lens else None}

def coverage_stats(old,new,keys):
    old_sum=new_sum=kept=removed=added=0
    cells_changed=0
    for key in keys:
        a,b=coverage(old.get(key,{})),coverage(new.get(key,{}))
        old_sum+=a.sum();new_sum+=b.sum();kept+=np.minimum(a,b).sum()
        removed+=np.maximum(a-b,0).sum();added+=np.maximum(b-a,0).sum()
        cells_changed+=np.count_nonzero(a!=b)
    return {k:float(v)/60 for k,v in [('planned_hours',old_sum),('db_hours',new_sum),
            ('kept_hours',kept),('removed_hours',removed),('added_hours',added)]}|{
            'kept_percent':float(kept/old_sum*100) if old_sum else None,
            'changed_minute_cells':int(cells_changed)}

SUMMARIES=[];LOCATIONS=[];HOURLY=[];DURATION=[];GROUPS=[]
for entry in sorted(REGISTRY['reports'],key=lambda x:x['period_start']):
    week=entry['period_start']
    old=read_plan(entry);new,raw=read_actual(week,entry['period_finish_inclusive'])
    assert sum(sum(c.values()) for c in old.values())==entry['slots']
    keys=set(old)|set(new)
    first=len(EVENTS)
    for key in sorted(keys):classify(week,key,old.get(key,Counter()),new.get(key,Counter()))
    events=EVENTS[first:]
    categories={}
    for category in sorted({e['category'] for e in events}):
        e=[e for e in events if e['category']==category]
        categories[category]={'operations':sum(x['operations'] for x in e),
                              'old_shifts':sum(x['old_shifts'] for x in e),
                              'new_shifts':sum(x['new_shifts'] for x in e)}
    a,b=length_stats(old),length_stats(new)
    assert sum(x['old_shifts'] for x in categories.values())==a['shifts']
    assert sum(x['new_shifts'] for x in categories.values())==b['shifts']
    assert abs(sum(e['old_hours'] for e in events)-a['courier_hours'])<1e-8
    assert abs(sum(e['new_hours'] for e in events)-b['courier_hours'])<1e-8
    oldloc={k[0] for k in old};newloc={k[0] for k in new}
    exact=sum(sum((old.get(k,Counter())&new.get(k,Counter())).values()) for k in keys)
    full_equal_intervals=sum(1 for k in keys for iv,n in old.get(k,{}).items() if n==new.get(k,{}).get(iv,0))
    full_equal_places=sum(n for k in keys for iv,n in old.get(k,{}).items() if n==new.get(k,{}).get(iv,0))
    quantity_changes=[]
    for key in keys:
        for interval in set(old.get(key,{}))&set(new.get(key,{})):
            x,y=old[key][interval],new[key][interval]
            if x!=y:quantity_changes.append({'location_id':key[0],'date':key[1],'vehicle':key[2],
                                           'interval':fmt(interval),'before':x,'after':y})
    summary={'week':week,'finish':entry['period_finish_inclusive'],'plan':a,'db':b,
             'exact_places':exact,'exact_percent':exact/a['shifts']*100,
             'categories':categories,'coverage':coverage_stats(old,new,keys),
             'coverage_common_locations':coverage_stats(old,new,[k for k in keys if k[0] in oldloc&newloc]),
             'fully_equal_interval_vehicle_groups':full_equal_intervals,
             'places_in_fully_equal_interval_vehicle_groups':full_equal_places,
             'same_interval_quantity_changes':len(quantity_changes),
             'quantity_added_same_intervals':sum(max(x['after']-x['before'],0) for x in quantity_changes),
             'quantity_removed_same_intervals':sum(max(x['before']-x['after'],0) for x in quantity_changes),
             'plan_locations':len(oldloc),'db_locations':len(newloc),
             'missing_locations':[{'id':k,'name':NAMES[k]} for k in sorted(oldloc-newloc)],
             'added_locations':[{'id':k,'name':NAMES[k]} for k in sorted(newloc-oldloc)],
             'db_rows':len(raw),'zeroed_rows':sum(int(r['car_courier_demand'] or 0)+int(r['foot_bicycle_courier_demand'] or 0)==0 for r in raw),
             'manually_marked_rows':sum(r['is_manually_changed']=='t' for r in raw),
             'by_vehicle':{v:{'plan':length_stats({k:c for k,c in old.items() if k[2]==v}),
                                'db':length_stats({k:c for k,c in new.items() if k[2]==v}),
                                'coverage':coverage_stats(old,new,[k for k in keys if k[2]==v])} for v in ['auto','bike']}}
    SUMMARIES.append(summary)
    for loc in sorted(oldloc|newloc):
        loc_keys=[k for k in keys if k[0]==loc]
        lo={k:c for k,c in old.items() if k[0]==loc};ln={k:c for k,c in new.items() if k[0]==loc}
        le=[e for e in events if e['location_id']==loc]
        row={'week':week,'location_id':loc,'location_name':NAMES[loc],'outside_mkad':OUTSIDE.get(loc,False),
             'planned_shifts':length_stats(lo)['shifts'],'db_shifts':length_stats(ln)['shifts'],
             'exact_places':sum(x['old_shifts'] for x in le if x['category']=='unchanged'),
             **coverage_stats(old,new,loc_keys)}
        row['exact_percent']=row['exact_places']/row['planned_shifts']*100 if row['planned_shifts'] else None
        row['net_hours']=row['db_hours']-row['planned_hours']
        for cat in categories:
            row[cat+'_old']=sum(x['old_shifts'] for x in le if x['category']==cat)
        LOCATIONS.append(row)
    for key in sorted(keys):
        x,y=old.get(key,Counter()),new.get(key,Counter())
        GROUPS.append({'week':week,'location_id':key[0],'location_name':NAMES[key[0]],'date':key[1],
                       'weekday':datetime.fromisoformat(key[1]).weekday(),'vehicle':key[2],
                       'before':' + '.join(f'{fmt(iv)} ×{n}' for iv,n in sorted(x.items())),
                       'after':' + '.join(f'{fmt(iv)} ×{n}' for iv,n in sorted(y.items())),
                       **coverage_stats(old,new,[key])})
        agrid,bgrid=coverage(x),coverage(y)
        for h in range(24):
            left,right=agrid[h*60:(h+1)*60],bgrid[h*60:(h+1)*60]
            if not (left.any() or right.any()):continue
            HOURLY.append({'week':week,'location_id':key[0],'location_name':NAMES[key[0]],'date':key[1],
                           'weekday':datetime.fromisoformat(key[1]).weekday(),'vehicle':key[2],'hour':h,
                           'planned':float(left.mean()),'db':float(right.mean()),
                           'removed_hours':float(np.maximum(left-right,0).sum()/60),
                           'added_hours':float(np.maximum(right-left,0).sum()/60)})
    for key,counter in old.items():
        exact_counter=counter&new.get(key,Counter())
        for interval,n in counter.items():
            length=interval[1]-interval[0]
            bucket=('under4' if length<240 else '4_to_under8' if length<480 else '8_to_under10' if length<600 else '10_to_under12' if length<720 else '12_to14' if length<=840 else 'over14')
            DURATION.append({'week':week,'duration_bucket':bucket,'vehicle':key[2],'planned':n,
                             'exact':exact_counter.get(interval,0)})
    print(json.dumps(summary,ensure_ascii=False,indent=2))

def write_csv(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

for name,rows in [('changes.csv',EVENTS),('by_location.csv',LOCATIONS),('by_hour.csv',HOURLY),
                  ('by_location_day_vehicle.csv',GROUPS),('duration_retention.csv',DURATION)]:write_csv(name,rows)
result={'source':'local coffee_tables_16_12_2026.dump; snapshot through 2026-12-16 15:34 MSK',
        'method':{'unit':'one courier place; transport/date/location fixed for matching',
                  'steps':['exact interval places','joint maximum-resource exact contiguous merges/splits',
                           'one-to-one overlapping interval match with IoU >= 0.5, maximum overlap',
                           'unmatched source/target places'],
                  'limitations':'No edit history ties published rows to proposed slots. Merge/split/move categories are inferred, not proof of actual editing actions. Removed/added means unmatched after this deterministic procedure. DB plans are a snapshot, not completed shifts or optimal demand.',
                  'zero_rows':'Rows with zero demand in both vehicle groups are not active shifts.',
                  'plans':'Confirmed sent-to-business local reports from business_reports_registry.json, SHA256 verified.'},
        'weeks':SUMMARIES}
(OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('ALL PLACE AND HOUR RECONCILIATIONS PASSED')
