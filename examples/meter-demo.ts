
// 同一基础货量下的混合读数拟合演示：
//   1) 公共漂移（两台表共享漂移来源，特征方向重合）
//   2) 读数缺报（其中一台缺报）
//   3) 补一台不经过共享来源的独立计量器
// 运行：node dist/examples/meter-demo.js
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {dirname,join} from 'node:path';
import {readProblem,readRules} from '../src/domain/problem.js';
import {mixedFit,extendFit,type MixedFitResult} from '../src/analysis/mixed-fit.js';

const here=dirname(fileURLToPath(import.meta.url));
const root=join(here,'..','..');
const load=(name:string)=>JSON.parse(readFileSync(join(root,'examples',name),'utf8'));

const problem=readProblem(load('meters.json'));
const rules=readRules();
const base=load('mixed-base.json');
const missing=load('mixed-missing.json');
const independent=load('mixed-independent.json');

function line(text='') {console.log(text);}
function fmt(values:(number|null)[],digits=4) {
  return '['+values.map(v=>v===null?'  null ':v.toFixed(digits).padStart(7)).join(', ')+']';
}

function summarize(title:string, r:MixedFitResult) {
  line('── '+title);
  line('  有效读数 '+r.observations+'，缺报 '+(r.excluded.length?r.excluded.join('、'):'无'));
  line('  数据信息秩 '+r.effectiveRank+' / 参数 '+r.parameters.length);
  line('  参数        '+r.parameters.map(t=>t.name.padStart(8)).join(' '));
  line('  后验均值    '+fmt(r.posterior));
  line('  后验标准差  '+fmt(r.standardDeviation));
  line('  先验标准差  '+fmt(r.priorStandardDeviation));
  line('  数据核定    '+r.dataIdentified.map(v=>v?'   是  ':'   否  ').join(' '));
  line('  可验证组合  '+(r.verifiable.length
    ?r.verifiable.map(v=>v.label+'(rv='+v.relativeVariance.toFixed(2)+')').join('；')
    :'无（没有任何线性组合被读数验证到先验方差的一半以下）'));
  if (r.ambiguityGroups.length) {
    line('  偏差不可区分来源：');
    for (const g of r.ambiguityGroups) {
      line('    · '+g.members.map(m=>m.name).join('、')+' —— '+g.explanation);
    }
  }
  line('  数据梯度(行空间) '+fmt(r.gradient.rowSpace));
  line('  数据梯度(零空间) '+fmt(r.gradient.nullComponent)+'  ← 未核定方向上数据不提供更新');
  line('  读数角色 '+r.readings.map(x=>x.name+':'+x.role).join('  '));
  line();
}

line('═══════════════════════════════════════════════════════════════');
line('基础货量：来源 a=2、b=1；接续边 ax/ay/az/bx/by；特征 cold、wear');
line('两台计量器 M1、M2 跨边读数，共享漂移来源 common-drift');
line('═══════════════════════════════════════════════════════════════');
line();

const rBase=mixedFit(problem,rules,base);
summarize('情形一：公共漂移，两份读数方向重合',rBase);

const rMissing=mixedFit(problem,rules,missing);
summarize('情形二：M2 缺报，只剩一份有效读数',rMissing);

const extension=extendFit(problem,rules,base,independent);
summarize('情形三：补入独立计量器 M3（不经过 common-drift）',extension.after);

line('── 增量分析：M3 真正解除了哪一项限制');
line('  新被核定的参数   '+(extension.lifted.length
  ?extension.lifted.map(x=>x.parameter).join('、'):'无'));
line('  被打破的零方向   '+extension.brokenNullDirections
  .map(d=>d.members.join('、')+'（获得信息 '+d.gainedInformation.toFixed(3)+'）').join('；'));
line('  新可验证组合     '+(extension.effectiveCombinationsGained.length
  ?extension.effectiveCombinationsGained.map(g=>g.label).join('、'):'无'));
line('  后验更新方向     '+fmt(extension.updateDirection));
line('  更新幅度         '+extension.updateMagnitude.toFixed(4));
line();

const sharedCounter=extendFit(problem,rules,base,{probes:[
  {name:'m3-shared',arcs:['ax'],measured:.92,variance:.01,meter:'M3',
    driftSources:['common-drift']},
]});
line('── 反例：新表仍经过同一共享来源且方向重合');
line('  解除限制数 '+sharedCounter.lifted.length+'，打破零方向数 '
  +sharedCounter.brokenNullDirections.length+'，信息秩 '+sharedCounter.after.effectiveRank
  +'（与基线 '+sharedCounter.before.effectiveRank+' 相同）');
line('  结论：再多一份同方向、同误差来源的抄表，也不会增加可核定信息。');
