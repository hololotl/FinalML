import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent
h=pd.read_csv(OUT/'by_hour.csv',dtype={'location_id':str})
l=pd.read_csv(OUT/'by_location.csv',dtype={'location_id':str})
e=pd.read_csv(OUT/'changes.csv',dtype={'location_id':str})
d=pd.read_csv(OUT/'duration_retention.csv')
g=pd.read_csv(OUT/'by_location_day_vehicle.csv',dtype={'location_id':str})
raw=pd.read_csv(OUT/'local_db_slots.csv',dtype={'location_id':str})
periods=['00–06','06–09','09–11','11–15','15–18','18–21','21–24']
time_rows=[]
for week in sorted(h.week.unique()):
    common=set(l[(l.week==week)&(l.planned_shifts>0)&(l.db_shifts>0)].location_id)
    x=h[(h.week==week)&h.location_id.isin(common)].copy()
    x['period']=pd.cut(x.hour,[-1,5,8,10,14,17,20,23],labels=periods)
    for (vehicle,period),rows in x.groupby(['vehicle','period'],observed=True):
        time_rows.append({'week':week,'vehicle':vehicle,'period':str(period),
                          'planned_hours':float(rows.planned.sum()),'db_hours':float(rows.db.sum()),
                          'net_hours':float(rows.db.sum()-rows.planned.sum()),
                          'removed_hours':float(rows.removed_hours.sum()),'added_hours':float(rows.added_hours.sum())})
pd.DataFrame(time_rows).to_csv(OUT/'time_segments_common_locations.csv',index=False)
h['delta']=h.db-h.planned
recurring=h.groupby(['location_id','location_name','vehicle','hour']).agg(
    observed_dates=('delta','size'),dates_increased=('delta',lambda x:int((x>0).sum())),
    dates_decreased=('delta',lambda x:int((x<0).sum())),net_hours=('delta','sum'),
    mean_delta=('delta','mean')).reset_index()
recurring=recurring[recurring.observed_dates==14]
recurring.to_csv(OUT/'recurring_hourly_changes.csv',index=False)
ret=d.groupby('duration_bucket')[['planned','exact']].sum().reset_index()
ret['exact_percent']=ret.exact/ret.planned*100
raw['hours']=(raw.finish_time-raw.start_time)/3600000
raw['places']=raw.car_courier_demand+raw.foot_bicycle_courier_demand
raw['start_hour']=raw.start_msk.str[11:13].astype(int)
short=raw[(raw.hours<4)&(raw.places>0)]
merge=e[e.category=='merge'].copy()
mergelong=merge[merge.new_hours/merge.new_shifts>14]
missing=l[(l.planned_shifts>0)&(l.db_shifts==0)]
result={
 'time_segments_common_locations':time_rows,
 'duration_retention':ret.to_dict(orient='records'),
 'recurring_increases':recurring[recurring.dates_increased>=12].sort_values('net_hours',ascending=False).to_dict(orient='records'),
 'recurring_decreases':recurring[recurring.dates_decreased>=12].sort_values('net_hours').to_dict(orient='records'),
 'short_db_shifts':int(short.places.sum()),
 'short_db_shifts_at_night_22_to08':int(short.loc[(short.start_hour<8)|(short.start_hour>=22),'places'].sum()),
 'short_db_by_location':short.groupby('location_name').places.sum().sort_values(ascending=False).to_dict(),
 'exact_merge_operations':int(merge.operations.sum()),'exact_merge_operations_above_14h':int(mergelong.operations.sum()),
 'missing_location_hours_by_week':missing.groupby('week').planned_hours.sum().to_dict(),
 'missing_locations_both_weeks':sorted(set(missing[missing.week=='2026-12-14'].location_name)&set(missing[missing.week=='2026-12-21'].location_name)),
 'merge_examples':merge.groupby(['location_name','before','after']).operations.sum().sort_values(ascending=False).head(18).reset_index().to_dict(orient='records'),
 'examples':g[(g.location_id.isin(['29','69','30','479','54','11']))&g.date.isin(['2026-12-14','2026-12-21'])].to_dict(orient='records'),
 'shared_history_diagnostics':[
   {'location':'БТ Усачева','schedules':105,'shared_schedules':101},
   {'location':'БТ Покровка','schedules':25,'shared_schedules':25},
   {'location':'Нева','schedules':29,'shared_schedules':29}
 ],
 'shared_history_period':'2026-11-16 inclusive to 2026-12-14 exclusive; schedule records, not distinct people',
 'work_hours_diagnostic':'Кутузовский и Аркус: work_hours 22–07 каждый день; в опубликованных слотах есть покрытие до 08 во все 14 дат.'
}
(OUT/'patterns.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
print('Short DB shifts:',result['short_db_shifts'],'night',result['short_db_shifts_at_night_22_to08'])
print('Merges:',result['exact_merge_operations'],'above14:',result['exact_merge_operations_above_14h'])
print(ret.to_string(index=False))
