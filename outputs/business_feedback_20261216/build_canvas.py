import csv
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
payload={'summary':json.loads((OUT/'summary.json').read_text()),
         'patterns':json.loads((OUT/'patterns.json').read_text()),
         'locations':rows('by_location.csv'),'groups':rows('by_location_day_vehicle.csv'),
         'events':rows('changes.csv'),'hourly':rows('by_hour.csv')}
from collections import defaultdict
aggregated=defaultdict(lambda:{'planned':0.0,'db':0.0})
for row in payload['hourly']:
    key=tuple(row[k] for k in ['week','location_id','vehicle','hour'])
    aggregated[key]['planned']+=float(row['planned'])
    aggregated[key]['db']+=float(row['db'])
payload['hourly']=[dict(zip(['week','location_id','vehicle','hour'],key))|values for key,values in aggregated.items()]
payload['locations']=[{key:row[key] for key in ['week','location_id','location_name','planned_shifts','db_shifts','exact_percent','planned_hours','db_hours','net_hours']} for row in payload['locations']]
payload['groups']=[{key:row[key] for key in ['week','location_id','date','vehicle','before','after']} for row in payload['groups']]
payload['events']=[{key:row[key] for key in ['week','location_id','location_name','date','vehicle','category','before','after','operations']} for row in payload['events']]
payload['patterns']={'time_segments_common_locations':payload['patterns']['time_segments_common_locations']}
template=r'''import {H1,H2,Text,Stack,Row,Grid,Stat,Table,Select,TextInput,Button,BarChart,useState,useHostTheme} from "cursor/canvas";
type Obj = Record<string, any>;
const DATA: {summary: Obj; patterns: Obj; locations: Obj[]; groups: Obj[]; events: Obj[]; hourly: Obj[]} = __DATA__;
const labels: Record<string,string> = {unchanged:"Тот же интервал",merge:"Объединение без изменения покрытия",split:"Разделение без изменения покрытия",extended:"Удлинён",shortened:"Укорочен",shifted_same_duration:"Перенесён, длина прежняя",moved_and_resized:"Перенесён и изменена длина",removed_unmatched:"Исходный без найденной замены",added_unmatched:"Новый без найденного предшественника"};
const order = ["unchanged","merge","split","extended","shortened","shifted_same_duration","moved_and_resized","removed_unmatched","added_unmatched"];
const num=(v:any,d=0)=>Number(v).toLocaleString("ru-RU",{maximumFractionDigits:d});
const pct=(v:any)=>num(v,1)+"%";
const vehicle=(v:string)=>v==="auto"?"Авто":"Пеший / вело / мото";
export default function Report(){
 const theme=useHostTheme();
 const [week,setWeek]=useState("2026-12-14");
 const [search,setSearch]=useState("");
 const [selected,setSelected]=useState("all");
 const [movement,setMovement]=useState("all");
 const [category,setCategory]=useState("all");
 const [page,setPage]=useState(0);
 const summary: Obj=DATA.summary.weeks.find((x:Obj)=>x.week===week);
 const locations=DATA.locations.filter(x=>x.week===week&&x.location_name.toLowerCase().includes(search.toLowerCase()));
 const options=DATA.locations.filter(x=>x.week===week).sort((a,b)=>a.location_name.localeCompare(b.location_name,"ru"));
 const groups=DATA.groups.filter(x=>x.week===week&&(selected==="all"||x.location_id===selected)&&(movement==="all"||x.vehicle===movement));
 const events=DATA.events.filter(x=>x.week===week&&(selected==="all"||x.location_id===selected)&&(movement==="all"||x.vehicle===movement)&&(category==="all"||x.category===category));
 const filteredHourly=DATA.hourly.filter(x=>x.week===week&&(selected==="all"||x.location_id===selected)&&(movement==="all"||x.vehicle===movement));
 const chartHours=Array.from({length:24},(_,i)=>i);
 const chartOld=chartHours.map(h=>filteredHourly.filter(x=>+x.hour===h).reduce((s,x)=>s+ +x.planned,0));
 const chartNew=chartHours.map(h=>filteredHourly.filter(x=>+x.hour===h).reduce((s,x)=>s+ +x.db,0));
 const common=DATA.patterns.time_segments_common_locations.filter((x:Obj)=>x.week===week);
 return <Stack gap={20} style={{padding:24,maxWidth:1400,color:theme.text.primary}}>
  <H1>Как изменили потребность после отправки бизнесу</H1>
  <Text tone="secondary">Две недели декабря 2026 года. Источник: подтверждённые отчёты для бизнеса и локальный дамп от 16 декабря. Это опубликованный план на момент выгрузки, а не фактические выходы курьеров. Расчёт потребности не менялся.</Text>
  <Row gap={14}><Select value={week} onChange={v=>{setWeek(v);setSelected("all");setPage(0)}} options={[{value:"2026-12-14",label:"14–20 декабря"},{value:"2026-12-21",label:"21–27 декабря"}]}/><Text size="small">Одна смена здесь — одно место курьера; строка с количеством 3 считается как 3 смены.</Text></Row>
  <Grid columns={3} gap={18}>
   <Stat value={num(summary.exact_places)+" / "+num(summary.plan.shifts)} label={"Тот же интервал: "+pct(summary.exact_percent)}/>
   <Stat value={pct(summary.coverage.kept_percent)} label="Исходных курьеро-часов сохранилось на том же месте и времени"/>
   <Stat value={num(summary.db.courier_hours-summary.plan.courier_hours,1)+" ч"} label="Суммарное изменение курьеро-часов"/>
  </Grid>
  <H2>Полная раскладка сопоставления смен</H2>
  <Table headers={["Что обнаружено","Операций / мест","Исходных смен","В опубликованном плане"]} rows={order.map(k=>[labels[k],num(summary.categories[k]?.operations??0),num(summary.categories[k]?.old_shifts??0),num(summary.categories[k]?.new_shifts??0)])}/>
  <Text size="small" tone="secondary">Категории не пересекаются: суммы столбцов равны {num(summary.plan.shifts)} и {num(summary.db.shifts)}. Сначала сопоставлены точные интервалы, затем непрерывные объединения/разделения, затем пары с перекрытием не менее 50% объединённого интервала. Остатки обозначают отсутствие найденной замены. Истории действий диспетчеров нет, поэтому это реконструкция по результату.</Text>
  <Text size="small">Более строгий критерий — совпали и интервал, и всё количество на нём: {num(summary.places_in_fully_equal_interval_vehicle_groups)} мест в {num(summary.fully_equal_interval_vehicle_groups)} группах. На совпавших интервалах количество менялось в {summary.same_interval_quantity_changes} случаях.</Text>
  <H2>Структура плана и сохранённое покрытие</H2>
  <Table headers={["Показатель","Отправили бизнесу","В базе сейчас"]} rows={[
   ["Всего мест в сменах",num(summary.plan.shifts),num(summary.db.shifts)],
   ["Курьеро-часы",num(summary.plan.courier_hours,1),num(summary.db.courier_hours,1)],
   ["Средняя длительность, ч",num(summary.plan.mean_hours,2),num(summary.db.mean_hours,2)],
   ["Смены 4–<8 часов",summary.plan["4_to_under8"],summary.db["4_to_under8"]],
   ["Смены 12–14 часов",summary.plan["12_to14"],summary.db["12_to14"]],
   ["Смены больше 14 часов",summary.plan.over14,summary.db.over14],
   ["Смены короче 4 часов",summary.plan.under4,summary.db.under4]
  ]}/>
  <Text>На ресторанах, присутствующих в обоих планах, сохранилось {pct(summary.coverage_common_locations.kept_percent)} исходных курьеро-часов. Там убрали {num(summary.coverage_common_locations.removed_hours,1)} ч и добавили {num(summary.coverage_common_locations.added_hours,1)} ч. Сохранение часа — минимум исходного и нового количества курьеров в одну и ту же минуту.</Text>
  <H2>Повторяющиеся изменения на обеих неделях</H2>
  <Table headers={["Ресторан / транспорт","Время","Дней с увеличением","Средняя добавка курьеров"]} rows={[
   ["Украинский / авто","18–19","14 из 14","+6,07"],
   ["Кутузовский / авто","07–08","14 из 14","+4,93"],
   ["Аркус / авто","07–08","14 из 14","+2,00"],
   ["Опен Мичуринский / велогруппа","16–17","14 из 14","+1,79"],
   ["Maroon / авто","22–23","14 из 14","+2,36"],
   ["Черёмушки / авто","08–09","сократили 14 из 14","−2,14"]
  ]}/>
  <Text size="small" tone="secondary">Две плановые недели дают кандидатов на устойчивые правила. Это ещё не доказательство оптимального количества курьеров. Повторение может отражать один и тот же шаблон планирования диспетчеров.</Text>
  <H2>Как меняли часы по времени суток</H2>
  <Text size="small">Только рестораны с активными слотами и в исходном плане, и в базе. Единица — суммарные курьеро-часы за выбранную неделю.</Text>
  <Table headers={["Транспорт","Период","Отправлено, ч","База, ч","Разница, ч"]} rows={common.map((x:Obj)=>[vehicle(x.vehicle),x.period,num(x.planned_hours,1),num(x.db_hours,1),num(x.net_hours,1)])}/>
  <H2>Список ресторанов</H2>
  <TextInput value={search} onChange={setSearch} placeholder="Поиск по названию"/>
  {locations.length>0&&<Table headers={["Ресторан","Смены: план / база","Тот же интервал","Часы: план / база","Разница, ч"]} rows={locations.sort((a,b)=>Math.abs(+b.net_hours)-Math.abs(+a.net_hours)).map(x=>[x.location_name,`${x.planned_shifts} / ${x.db_shifts}`,x.exact_percent?pct(x.exact_percent):"0%",`${num(x.planned_hours,1)} / ${num(x.db_hours,1)}`,num(x.net_hours,1)])}/>}
  <H2>Проверить конкретный ресторан</H2>
  <Row wrap gap={12}>
   <Select value={selected} onChange={v=>{setSelected(v);setPage(0)}} options={[{value:"all",label:"Все рестораны"},...options.map(x=>({value:x.location_id,label:x.location_name}))]}/>
   <Select value={movement} onChange={v=>{setMovement(v);setPage(0)}} options={[{value:"all",label:"Оба транспорта"},{value:"auto",label:"Авто"},{value:"bike",label:"Велогруппа"}]}/>
  </Row>
  {filteredHourly.length>0&&<Stack gap={8}><Text weight="semibold">Покрытие в течение суток — сумма курьеро-часов за неделю по каждому часу</Text>
  <Text size="small">Ось X — начало часа, МСК. Ось Y — курьеро-часы выбранных ресторанов за неделю.</Text>
  <BarChart categories={chartHours.map(h=>`${h}:00`)} series={[{name:"Отправлено бизнесу",data:chartOld,tone:"neutral"},{name:"В опубликованном плане",data:chartNew,tone:"info"}]} height={260} showValues={false}/></Stack>}
  {selected!=="all"&&groups.length>0&&<Table headers={["Дата","Транспорт","Исходные интервалы × количество","Интервалы в базе × количество"]} rows={groups.map(x=>[x.date,vehicle(x.vehicle),x.before||"—",x.after||"—"])}/>}
  <Select value={category} onChange={v=>{setCategory(v);setPage(0)}} options={[{value:"all",label:"Все виды изменений"},...order.map(k=>({value:k,label:labels[k]}))]}/>
  {events.length>0&&<Table headers={["Ресторан / дата","Транспорт","Категория","Было","Стало","Повторов"]} rows={events.slice(page*50,page*50+50).map(x=>[`${x.location_name}, ${x.date}`,vehicle(x.vehicle),labels[x.category],x.before||"—",x.after||"—",x.operations])}/>}
  {events.length>50&&<Row gap={10}><Button disabled={page===0} onClick={()=>setPage(page-1)}>Назад</Button><Text size="small">{page+1} / {Math.ceil(events.length/50)}</Text><Button disabled={(page+1)*50>=events.length} onClick={()=>setPage(page+1)}>Дальше</Button></Row>}
  <H2>Что имеет смысл улучшать</H2>
  <Text>1. Сначала отделить общие курьерские назначения от независимой потребности ресторанов. В обеих неделях нет опубликованных слотов БТ Усачевой, БТ Покровки, Невы и Rockets Валовой. За 16 ноября – 13 декабря у БТ Усачевой 101 из 105 записей расписания привязаны к нескольким точкам, у БТ Покровки 25 из 25, у Невы 29 из 29. Это кандидат на объяснение дублирующей потребности, а не повод автоматически отключать рестораны.</Text>
  <Text>2. Согласовать часы ночных точек. В work_hours Кутузовский и Аркус заканчивают работу в 07:00, а в опубликованном плане оба получают покрытие 07–08 на все 14 дат. При строгом соблюдении work_hours алгоритм сам этого добавить не может.</Text>
  <Text>3. Настраивать нарезку по ресторану. Из 133 точных объединений 67 дают смены длиннее 14 часов. При действующем лимите полностью воспроизвести эти объединения невозможно. При этом коротких смен в базе больше: 371 против 128 за две недели, из них 299 начинаются в ночном окне 22–08. Глобальный запрет коротких смен не соответствует опубликованному плану.</Text>
  <Text>4. Разобрать повторяющиеся прибавки на Украинском, Maroon, Опен Мичуринском и ранние сокращения на Черёмушках по этапам расчёта. Не переносить среднюю прибавку автоматически на всю сеть.</Text>
  <Text size="small" tone="secondary">Файлы проверки: outputs/business_feedback_20261216/. Подтверждённые исходные отчёты — business_reports_registry.json. Исключено 157 строк с нулевой потребностью в обоих транспортах. Новые и отсутствующие рестораны входят в общую картину, но исключены из таблицы времени суток. Данные не позволяют доказать, что каждая отсутствующая смена была именно удалена, а не заменена другой группой интервалов.</Text>
 </Stack>
}
'''
path=Path('/tmp/published-demand-december-2026.canvas.tsx')
path.write_text(template.replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)))
print(path,'bytes',path.stat().st_size)
