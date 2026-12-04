
import {strict as a} from 'node:assert';
import test from 'node:test';
import {readRules} from '../src/domain/problem.js';
import {mixedFit,extendFit,type MixedFitResult} from '../src/analysis/mixed-fit.js';
import {close,meters,meterProbes} from './support.js';

const driftOnly={meterVariance:0};

function names(groups:{members:{name:string}[]}[]) {
  return groups.map(g=>g.members.map(m=>m.name).sort());
}

test('共享漂移与代价特征效果相同时，数值最优系数也不被核定', () => {
  const p=meters();
  const r=mixedFit(p,readRules(),{probes:meterProbes,...driftOnly});
  a.equal(r.state,'checked');
  // 两条读数在特征空间同向，叠加公共漂移后数据信息秩为 1、参数共 3 个。
  a.equal(r.observations,2);
  a.equal(r.effectiveRank,1);
  a.equal(r.parameters.map(t=>t.name).join(','),'cold,wear,漂移:D');
  // 即便后验给出了有限数值，没有任何参数被数据核定。
  a.ok(r.posterior.every(Number.isFinite));
  a.deepEqual(r.dataIdentified,[false,false,false]);
  // 零空间里必须出现“特征 + 漂移”的混淆方向。
  const joined=r.nullDirections.flatMap(d=>d.members.map(m=>m.name));
  a.ok(joined.includes('漂移:D'));
  a.ok(joined.includes('cold')||joined.includes('wear'));
  const explained=r.ambiguityGroups.some(g=>g.explanation.includes('共同偏差与代价特征'));
  a.ok(explained);
  // 秩不足时没有任何线性组合跨过可验证阈值。
  a.equal(r.verifiable.length,0);
  // 数据梯度在零空间方向上的分量为零：数据不提供该方向的更新。
  close(max(r.gradient.nullComponent),0,1e-9);
});

test('同一抄表证据的两份读数归并为一份，不产生重复支持', () => {
  const p=meters();
  const naive=mixedFit(p,readRules(),{probes:[
    ...meterProbes,
    {name:'m1-copy',arcs:['ax'],measured:.9,variance:.01,meter:'M1',driftSources:['D']},
  ],...driftOnly});
  const correct=mixedFit(p,readRules(),{probes:[
    {...meterProbes[0],evidence:'E-77'},
    {name:'m1-copy',arcs:['ax'],measured:.9,variance:.01,meter:'M1',
      driftSources:['D'],evidence:'E-77'},
    meterProbes[1],
  ],...driftOnly});
  const single=mixedFit(p,readRules(),{probes:meterProbes,...driftOnly});
  a.equal(naive.observations,3);
  a.equal(correct.observations,2);
  a.deepEqual(correct.duplicates,[{evidence:'E-77',members:['m1','m1-copy'],canonical:'m1'}]);
  const roles=Object.fromEntries(correct.readings.map(x=>[x.name,x.role]));
  a.equal(roles['m1'],'canonical');
  a.equal(roles['m1-copy'],'duplicate');
  // 归并后的拟合与只有一份读数完全一致；朴素重复计数则会改动后验。
  a.deepEqual(correct.posterior,single.posterior);
  a.ok(naive.posterior.some((v,i)=>Math.abs(v-single.posterior[i])>1e-6));
});

test('同一证据的实测量或覆盖边不一致时拒绝归并', () => {
  const p=meters();
  a.throws(()=>mixedFit(p,readRules(),{probes:[
    {...meterProbes[0],evidence:'E-9'},
    {name:'m1-copy',arcs:['ay'],measured:.9,variance:.01,meter:'M1',
      driftSources:['D'],evidence:'E-9'},
    meterProbes[1],
  ],...driftOnly}),/覆盖的连接不一致/);
  a.throws(()=>mixedFit(p,readRules(),{probes:[
    {...meterProbes[0],evidence:'E-9'},
    {name:'m1-copy',arcs:['ax'],measured:.5,variance:.01,meter:'M1',
      driftSources:['D'],evidence:'E-9'},
    meterProbes[1],
  ],...driftOnly}),/实测量不一致/);
});

test('缺报读数被剔除并单列，剩余读数的可验证组合随之减少', () => {
  const p=meters();
  const full=mixedFit(p,readRules(),{probes:meterProbes,...driftOnly});
  const partial=mixedFit(p,readRules(),{probes:[
    meterProbes[0],{...meterProbes[1],measured:null},
  ],...driftOnly});
  a.deepEqual(partial.excluded,['m2']);
  a.equal(partial.observations,1);
  a.equal(partial.readings.find(x=>x.name==='m2')!.role,'missing');
  a.ok(partial.effectiveRank<=full.effectiveRank);
  a.equal(partial.verifiable.length,0);
});

test('仪器零漂进入待校参数，与漂移和特征共同报告偏差来源', () => {
  const p=meters();
  const r=mixedFit(p,readRules(),{probes:meterProbes,meterVariance:4,driftVariance:1});
  const kinds=Object.fromEntries(r.parameters.map(t=>[t.name,t.kind]));
  a.equal(kinds['零漂:M1'],'meter');
  a.equal(kinds['零漂:M2'],'meter');
  a.equal(kinds['漂移:D'],'drift');
  // 仪器项之间的差值只由两台表的独立噪声决定，是秩不足下信息最强的组合：
  // 它的相对方差必须低于任一仪器单项。
  const contrast=r.candidates.find(v=>v.label==='零漂:M1 − 零漂:M2')!;
  const singleMeter=r.candidates.find(v=>v.label==='零漂:M1')!;
  a.ok(contrast.relativeVariance<singleMeter.relativeVariance);
  a.ok(contrast.information>singleMeter.information);
  // 偏差来源在混淆组里被明确点名为仪器或漂移。
  const sources=r.ambiguityGroups.flatMap(g=>g.members.map(m=>m.kind));
  a.ok(sources.includes('meter')&&sources.includes('drift'));
});

test('独立计量器只解除它真正打破的零方向，并给出有效更新方向', () => {
  const p=meters();
  const added={probes:[
    {name:'m3',arcs:['ay'],measured:.7,variance:.01,meter:'M3',driftSources:[]},
  ]};
  const ext=extendFit(p,readRules(),{probes:meterProbes,...driftOnly},added);
  // 公共漂移被独立读数核定；两个特征仍共享一个结构零方向。
  a.deepEqual(ext.lifted.map(x=>x.parameter),['漂移:D']);
  a.equal(ext.after.effectiveRank,2);
  a.deepEqual(ext.after.dataIdentified,[false,false,true]);
  // 特征差成为新的可验证线性组合。
  a.ok(ext.effectiveCombinationsGained.some(g=>g.label==='cold − wear'));
  // 旧零空间沿新读数获得了正信息。
  a.ok(ext.brokenNullDirections.length>=1);
  a.ok(ext.brokenNullDirections.every(d=>d.gainedInformation>0));
  // 更新方向在新被核定的漂移参数上非零。
  a.ok(Math.abs(ext.updateDirection[2])>1e-9);
  a.ok(ext.updateMagnitude>0);
});

test('新表若仍经过同一共享来源且方向重合，不解除任何限制', () => {
  const p=meters();
  const ext=extendFit(p,readRules(),{probes:meterProbes,...driftOnly},{probes:[
    {name:'m3-shared',arcs:['ax'],measured:.92,variance:.01,meter:'M3',driftSources:['D']},
  ]});
  a.equal(ext.lifted.length,0);
  a.equal(ext.brokenNullDirections.length,0);
  a.equal(ext.effectiveCombinationsGained.length,0);
  a.equal(ext.after.effectiveRank,ext.before.effectiveRank);
});

test('后验协方差与信息谱一致，零方向参数的后验不确定性回到先验', () => {
  const p=meters();
  const r:MixedFitResult=mixedFit(p,readRules(),{probes:meterProbes,...driftOnly});
  for (let i=0;i<r.parameters.length;i++) {
    a.ok(r.standardDeviation[i]<=r.priorStandardDeviation[i]+1e-9);
    // 未核定参数不允许强收缩：后验标准差至少保留先验的 70%，
    // 数据只在与其他参数的差值方向上提供部分信息。
    if (!r.dataIdentified[i]) {
      a.ok(r.standardDeviation[i]>=0.7*r.priorStandardDeviation[i]);
    }
  }
  // 协方差对称正定。
  for (let i=0;i<r.covariance.length;i++) {
    for (let j=0;j<i;j++) close(r.covariance[i][j],r.covariance[j][i],1e-12);
    a.ok(r.covariance[i][i]>0);
  }
});

function max(values:number[]):number {
  return values.reduce((m,v)=>Math.max(m,Math.abs(v)),0);
}

test('共享漂移进入读数间协方差：相关读数不会被当成独立证据', () => {
  const p=meters();
  // 漂移方差远大于独立噪声时，两台表读数应高度相关，等效独立证据少于两条。
  const strong=mixedFit(p,readRules(),{probes:meterProbes,
    driftVariance:100,meterVariance:0,priorVariance:1e6});
  const weak=mixedFit(p,readRules(),{probes:meterProbes,
    driftVariance:1e-6,meterVariance:0,priorVariance:1e6});
  // 两种情形都仍秩不足，但强共享漂移下数据对特征差的信息显著更弱：
  // 相关性吃掉了本应来自“第二台表”的独立证据。
  const contrast=strong.candidates.find(c=>c.label==='cold − wear')!;
  const contrastWeak=weak.candidates.find(c=>c.label==='cold − wear')!;
  a.ok(contrast.information<contrastWeak.information);
  a.ok(contrastWeak.information/contrast.information>100);
  // 相对方差随信息量单调变化：信息越弱，后验相对先验缩减越少（rv 越大）。
  a.ok(contrast.relativeVariance>contrastWeak.relativeVariance);
  // 协方差对角元始终等于后验标准差平方（用相对容差，强漂移下方差量级较大）。
  for (const r of [strong,weak]) {
    r.covariance.forEach((row,i)=>{
      const scale=Math.max(1,Math.abs(row[i]));
      a.ok(Math.abs(row[i]-r.standardDeviation[i]**2)<=1e-10*scale);
    });
  }
});
