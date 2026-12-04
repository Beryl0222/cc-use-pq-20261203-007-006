
import type {Problem,SolveRules} from '../domain/problem.js';
import {dot, need, quantity, record, sum} from '../domain/validate.js';
import {add, diagonal, matVec, multiply, solveSymmetric,
  symmetricEigen, transpose, whitener, zeros} from '../numeric/linalg.js';
import {duplicateGroups, probes, type Probe} from './observations.js';
import {probeJacobian} from './identification.js';
import {linearRules} from '../numeric/adjoint.js';

interface VarianceTerm {
  key:string;
  kind:'drift'|'meter';
  variance:number;
}

interface FitOptions {
  priorVariance:number;
  driftVariance:number;
  meterVariance:number;
  rankTolerance:number;
  predictions:number[]|null;
}

export interface ParameterTag {
  index:number;
  name:string;
  kind:'feature'|'drift'|'meter';
  reference:string;
}

export interface AmbiguityGroup {
  members:ParameterTag[];
  direction:number[];
  information:number;
  explanation:string;
}

export interface ReadingReport {
  name:string;
  meter:string;
  evidence:string|null;
  role:'canonical'|'duplicate'|'missing';
  measured:number|null;
  prediction:number|null;
  residual:number|null;
  standardized:number|null;
}

export interface MixedFitResult {
  state:'checked'|'unavailable';
  cause?:string;
  parameters:ParameterTag[];
  posterior:number[];
  standardDeviation:number[];
  priorStandardDeviation:number[];
  dataIdentified:boolean[];
  effectiveRank:number;
  nullDirections:{vector:number[];information:number;members:ParameterTag[]}[];
  ambiguityGroups:AmbiguityGroup[];
  verifiable:{vector:number[];label:string;information:number;relativeVariance:number}[];
  verifiableCutoff:number;
  candidates:{vector:number[];label:string;information:number;relativeVariance:number;verifiable:boolean}[];
  readings:ReadingReport[];
  duplicates:{evidence:string;members:string[];canonical:string}[];
  gradient:{
    featureNames:string[];
    dataScore:number[];
    posteriorScore:number[];
    rowSpace:number[];
    nullComponent:number[];
  };
  covariance:number[][];
  information:number[][];
  residuals:number[];
  residualRms:number|null;
  observations:number;
  excluded:string[];
}

function readOptions(problem:Problem, raw:Record<string,unknown>):FitOptions {
  const n=problem.features.length;
  const predictions=raw.predictions===undefined?null:
    (raw.predictions as unknown[]).map((v,i)=>quantity(v,-1e9,1e9,'基线预测['+i+']'));
  need(predictions===null||predictions.length===problem.arcs.length,'基线预测与连接数不符');
  return {
    priorVariance:quantity(raw.priorVariance??4,1e-9,1e10,'特征先验方差'),
    driftVariance:quantity(raw.driftVariance??1,1e-10,1e10,'漂移源方差'),
    meterVariance:quantity(raw.meterVariance??0.25,0,1e10,'仪器零漂方差'),
    rankTolerance:quantity(raw.rankTolerance??1e-9,1e-14,1e-3,'信息秩阈值'),
    predictions,
  };
}

// 漂移项在某条读数上的载荷：同一漂移源每经过一次该读数覆盖的连接计一次，
// 这与“同一批箱在两处经过”的共享误差口径一致。
function driftLoading(probe:Probe, source:string):number {
  return probe.driftSources.filter(v=>v===source).length;
}

export function mixedFit(problem:Problem,rules:SolveRules,raw:unknown):MixedFitResult {
  const request=record(raw,['probes'],
    ['priorVariance','driftVariance','meterVariance','rankTolerance','predictions','linear'],'混合拟合请求');
  const all=probes(problem,request.probes);
  const options=readOptions(problem,request);
  const duplicates=duplicateGroups(all);
  const duplicateOf=new Map<string,string>();
  for (const g of duplicates) for (const member of g.members) {
    if (member!==g.canonical) duplicateOf.set(member,g.canonical);
  }
  const present=all.filter(p=>p.measured!==null);
  const effective=present.filter(p=>!duplicateOf.has(p.name));
  const excluded=all.filter(p=>p.measured===null).map(p=>p.name);
  const optionsLinear=linearRules(request.linear??{});

  const built=probeJacobian(problem,rules,all,optionsLinear);
  if (built.unavailable) {
    return emptyFailure(built.unavailable.cause,problem,all,duplicates,excluded);
  }
  const jacByName=new Map(built.rows.map(r=>[r.name,r]));
  const arcIndex=new Map(problem.arcs.map((a,i)=>[a.id,i]));

  // 参数表：先代价特征，再公共漂移源，最后仪器零漂；待校仪器/特征都在同一坐标系。
  const driftSources=[...new Set(effective.flatMap(p=>p.driftSources))].sort();
  // 仪器零漂方差为 0 时不建待校参数：没有先验宽度的方向无法承担偏差解释。
  const meters=[...new Set(effective.map(p=>p.meter))].sort()
    .filter(()=>options.meterVariance>0);
  const parameters:ParameterTag[]=[
    ...problem.features.map((name,i)=>({index:i,name,kind:'feature' as const,reference:name})),
    ...driftSources.map((name,i)=>({index:problem.features.length+i,name:'漂移:'+name,kind:'drift' as const,reference:name})),
    ...meters.map((name,i)=>({index:problem.features.length+driftSources.length+i,
      name:'零漂:'+name,kind:'meter' as const,reference:name})),
  ];
  const p=parameters.length;

  const varianceTerms:VarianceTerm[]=[
    ...driftSources.map(key=>({key,kind:'drift' as const,variance:options.driftVariance})),
    ...meters.map(key=>({key,kind:'meter' as const,variance:options.meterVariance})),
  ];
  const termColumn=new Map(varianceTerms.map((t,i)=>[t.kind+':'+t.key,problem.features.length+i]));

  const m=effective.length;
  const design=zeros(m,p);       // 未白化的增广设计矩阵 [J | 漂移载荷 | 仪器载荷]
  const independent=new Array<number>(m).fill(0);
  const y=new Array<number>(m).fill(0);
  const sharedLoadings=varianceTerms.map(()=>new Array<number>(m).fill(0));
  const effectiveNames:string[]=[];

  effective.forEach((probe,row)=>{
    effectiveNames.push(probe.name);
    const scaled=jacByName.get(probe.name)!;
    for (let j=0;j<problem.features.length;j++) design[row][j]=scaled.derivative[j]*scaled.scale;
    for (const source of driftSources) {
      design[row][termColumn.get('drift:'+source)!]=driftLoading(probe,source);
    }
    design[row][termColumn.get('meter:'+probe.meter)!]=1;
    independent[row]=probe.variance;
    for (let t=0;t<varianceTerms.length;t++) {
      const term=varianceTerms[t];
      sharedLoadings[t][row]=term.kind==='drift'?driftLoading(probe,term.key):
        (probe.meter===term.key?1:0);
    }
    const prediction=options.predictions===null?null:
      sum(probe.arcs.map(e=>options.predictions![arcIndex.get(e)!]));
    y[row]=prediction===null?probe.measured!:probe.measured!-prediction;
  });

  // 读数协方差 = 各表独立噪声对角项 + 共享来源（公共漂移、同表零漂）的方差外积。
  let covariance=diagonal(independent);
  for (let t=0;t<varianceTerms.length;t++) {
    const loading=sharedLoadings[t];
    for (let i=0;i<m;i++) for (let j=0;j<m;j++) {
      covariance[i][j]+=varianceTerms[t].variance*loading[i]*loading[j];
    }
  }
  const white=whitener(covariance);
  const xWhite=multiply(white,design);
  const yWhite=matVec(white,y);

  // 先验：特征系数围绕当前系数，漂移/零漂围绕零。脊保证信息矩阵正定，
  // 但近零信息方向的后验仍会显式标为未核定，而不是被数值解冒充。
  const priorMean=parameters.map(t=>t.kind==='feature'?problem.coefficients[t.index]:0);
  const priorVariance=parameters.map(t=>t.kind==='feature'?options.priorVariance:
    (t.kind==='drift'?options.driftVariance:options.meterVariance));
  const priorPrecision=diagonal(priorVariance.map(v=>1/v));
  const xt=transpose(xWhite);
  const dataInformation=multiply(xt,xWhite);
  const information=add(dataInformation,priorPrecision);
  const dataScore=matVec(xt,yWhite);
  const rhs=dataScore.map((v,i)=>v+priorPrecision[i][i]*priorMean[i]);
  const posterior=solveSymmetric(information,rhs);
  const covariancePosterior=invertSymmetric(information);

  const spectrum=symmetricEigen(dataInformation);
  const infoCutoff=Math.max(1e-30,(spectrum.values[0]??0)*options.rankTolerance);
  const effectiveRank=spectrum.values.filter(v=>v>infoCutoff).length;
  const nullDirections=spectrum.values.map((value,k)=>({
    value,
    vector:spectrum.vectors.map(row=>row[k]),
  })).filter(item=>item.value<=infoCutoff).map(item=>({
    vector:item.vector,information:item.value,
    members:parameters.filter((_,i)=>Math.abs(item.vector[i])>1e-9),
  }));

  const sd=parameters.map((_,i)=>Math.sqrt(Math.max(0,covariancePosterior[i][i])));
  const priorSd=priorVariance.map(v=>Math.sqrt(v));
  // 数据核定的判据是该参数单位方向落在数据信息行空间里的能量：
  // 若参数完全位于零空间（共同偏差与代价效果相同），即便数值解有限也不算核定。
  const rowSpaceProjector=makeRowSpaceProjector(dataInformation,options.rankTolerance);
  const dataIdentified=parameters.map((_,i)=>rowSpaceProjector[i][i]>1-Math.sqrt(options.rankTolerance));

  const ambiguityGroups=buildAmbiguityGroups(nullDirections,parameters,options.rankTolerance);
  const verifiableBuild=buildVerifiable(parameters,dataInformation,priorVariance);
  const verifiable=verifiableBuild.verifiable;

  const fitted=matVec(design,posterior);
  const whiteResidual=yWhite.map((v,i)=>v-matVec(xWhite,posterior)[i]);
  const residualRms=m?Math.sqrt(sum(whiteResidual.map(v=>v*v))/m):null;
  const readings=buildReadings(all,effectiveNames,posterior,design,parameters,options,arcIndex,duplicateOf);

  // 数据梯度在信息矩阵行空间内；沿零空间的分量为零——即便优化器给出一个
  // 有限系数，数据在该方向上也没有提供任何更新方向。
  const featureScore=dataScore.slice(0,problem.features.length);
  const posteriorScore=rhs.slice(0,problem.features.length).map((v,i)=>
    v-matVec(information,posterior)[i]);
  const fullDataScore=dataScore.slice();
  const rowSpace=matVec(rowSpaceProjector,fullDataScore);
  const nullComponent=fullDataScore.map((v,i)=>v-rowSpace[i]);

  return {
    state:'checked',
    parameters,
    posterior,
    standardDeviation:sd,
    priorStandardDeviation:priorSd,
    dataIdentified,
    effectiveRank,
    nullDirections,
    ambiguityGroups,
    verifiable,
    verifiableCutoff:verifiableBuild.cutoff,
    candidates:verifiableBuild.all,
    readings,
    duplicates,
    gradient:{
      featureNames:problem.features,
      dataScore:featureScore,
      posteriorScore,
      rowSpace:rowSpace.slice(0,problem.features.length),
      nullComponent:nullComponent.slice(0,problem.features.length),
    },
    covariance:covariancePosterior,
    information:dataInformation,
    residuals:whiteResidual,
    residualRms,
    observations:m,
    excluded,
  };
}

function invertSymmetric(system:number[][]):number[][] {
  const n=system.length;
  const out=zeros(n,n);
  for (let j=0;j<n;j++) {
    const basis=Array.from({length:n},(_,i)=>i===j?1:0);
    const column=solveSymmetric(system,basis);
    for (let i=0;i<n;i++) out[i][j]=column[i];
  }
  return out;
}

function makeRowSpaceProjector(dataInformation:number[][], tolerance:number):number[][] {
  const spectrum=symmetricEigen(dataInformation);
  const n=dataInformation.length;
  const cutoff=Math.max(1e-30,(spectrum.values[0]??0)*tolerance);
  const projector=zeros(n,n);
  for (let k=0;k<n;k++) {
    if (spectrum.values[k]<=cutoff) continue;
    const v=spectrum.vectors.map(row=>row[k]);
    for (let i=0;i<n;i++) for (let j=0;j<n;j++) projector[i][j]+=v[i]*v[j];
  }
  return projector;
}

function buildAmbiguityGroups(
  nullDirections:{vector:number[];information:number;members:ParameterTag[]}[],
  parameters:ParameterTag[], tolerance:number,
):AmbiguityGroup[] {
  const groups:AmbiguityGroup[]=[];
  for (const direction of nullDirections) {
    const members=direction.members;
    const kinds=new Set(members.map(m=>m.kind));
    let explanation:string;
    if (kinds.size===1&&members.every(m=>m.kind==='feature')) {
      explanation='该方向上的代价特征在所有有效读数中效果相同，只有组合可核定';
    } else if (kinds.has('feature')&&(kinds.has('drift')||kinds.has('meter'))) {
      explanation='共同偏差与代价特征在已有读数中效果相同，单独的特征系数未被核定';
    } else {
      explanation='共享误差源之间无法由现有读数区分';
    }
    groups.push({members:members.map(m=>parameters[m.index]),direction:direction.vector,
      information:direction.information,explanation});
  }
  return groups;
}

// 线性组合 c 的可验证性看后验相对先验的方差缩减：
// 相对方差 rv = c' Σ_post c / c' Σ_prior c。落在数据零空间里的组合 rv≈1，
// 被读数真正约束的组合 rv 显著小于 1。阈值取 rv <= 0.5（数据至少承担一半
// 该方向的不确定性），与信息秩的数值容差解耦，避免机器精度级的泄漏冒充证据。
const VERIFIABLE_RELATIVE_VARIANCE=0.5;

function buildVerifiable(parameters:ParameterTag[], dataInformation:number[][],
  priorVariance:number[]) {
  const n=parameters.length;
  const priorPrecision=diagonal(priorVariance.map(v=>1/v));
  const posteriorCovariance=invertSymmetric(add(dataInformation,priorPrecision));
  const candidates:{vector:number[];label:string}[]=[];
  for (let i=0;i<n;i++) {
    candidates.push({vector:Array.from({length:n},(_,k)=>k===i?1:0),label:parameters[i].name});
  }
  for (let i=0;i<n;i++) for (let j=i+1;j<n;j++) {
    candidates.push({
      vector:Array.from({length:n},(_,k)=>k===i?1:k===j?-1:0),
      label:parameters[i].name+' − '+parameters[j].name,
    });
  }
  const all=candidates.map(candidate=>{
    const information=quadratic(dataInformation,candidate.vector);
    const prior=sum(candidate.vector.map((v,k)=>v*v*priorVariance[k]));
    const posterior=quadratic(posteriorCovariance,candidate.vector);
    const relativeVariance=prior===0?1:posterior/prior;
    return {vector:candidate.vector,label:candidate.label,information,
      relativeVariance,verifiable:relativeVariance<=VERIFIABLE_RELATIVE_VARIANCE};
  });
  const verifiable=all.filter(item=>item.verifiable).sort((a,b)=>b.information-a.information);
  return {verifiable,cutoff:VERIFIABLE_RELATIVE_VARIANCE,all};
}

function largestDiagonal(m:number[][]):number {
  let value=0;
  for (let i=0;i<m.length;i++) value=Math.max(value,Math.abs(m[i][i]));
  return value;
}

function quadratic(m:number[][], v:number[]):number {
  const product=matVec(m,v);
  return dot(product,v);
}

function buildReadings(all:Probe[], effectiveNames:string[], posterior:number[],
  design:number[][], parameters:ParameterTag[], options:FitOptions,
  arcIndex:Map<string,number>, duplicateOf:Map<string,string>):ReadingReport[] {
  const rowByName=new Map(effectiveNames.map((name,i)=>[name,i]));
  return all.map(probe=>{
    const basePrediction=options.predictions===null?null:
      sum(probe.arcs.map(e=>options.predictions![arcIndex.get(e)!]));
    if (probe.measured===null) {
      return {name:probe.name,meter:probe.meter,evidence:probe.evidence,role:'missing' as const,
        measured:null,prediction:basePrediction,residual:null,standardized:null};
    }
    if (duplicateOf.has(probe.name)) {
      return {name:probe.name,meter:probe.meter,evidence:probe.evidence,role:'duplicate' as const,
        measured:probe.measured,prediction:null,residual:null,standardized:null};
    }
    const row=rowByName.get(probe.name)!;
    const fittedShift=dot(design[row],posterior);
    const prediction=basePrediction===null?fittedShift:basePrediction+fittedShift;
    const residual=probe.measured-prediction;
    return {name:probe.name,meter:probe.meter,evidence:probe.evidence,role:'canonical' as const,
      measured:probe.measured,prediction,residual,standardized:residual/Math.sqrt(probe.variance)};
  });
}

function emptyFailure(cause:string, problem:Problem, all:Probe[],
  duplicates:{evidence:string;members:string[];canonical:string}[], excluded:string[]):MixedFitResult {
  return {
    state:'unavailable',cause,
    parameters:problem.features.map((name,i)=>({index:i,name,kind:'feature' as const,reference:name})),
    posterior:[],standardDeviation:[],priorStandardDeviation:[],dataIdentified:[],
    effectiveRank:0,nullDirections:[],ambiguityGroups:[],verifiable:[],
    verifiableCutoff:0,candidates:[],
    readings:all.map(p=>({name:p.name,meter:p.meter,evidence:p.evidence,
      role:p.measured===null?'missing' as const:'canonical' as const,
      measured:p.measured,prediction:null,residual:null,standardized:null})),
    duplicates,gradient:{featureNames:problem.features,dataScore:[],posteriorScore:[],
      rowSpace:[],nullComponent:[]},
    covariance:[],information:[],residuals:[],residualRms:null,observations:0,excluded,
  };
}

// 追加独立计量器后的增量分析：在同一基础货量上比较限制解除与有效更新方向。
export interface ExtensionResult {
  before:MixedFitResult;
  after:MixedFitResult;
  lifted:{parameter:string;wasIdentified:boolean;nowIdentified:boolean}[];
  brokenNullDirections:{vector:number[];gainedInformation:number;members:string[]}[];
  updateDirection:number[];
  updateMagnitude:number;
  effectiveCombinationsGained:{label:string;information:number}[];
}

export function extendFit(problem:Problem,rules:SolveRules, baseRaw:unknown, addedRaw:unknown):ExtensionResult {
  const optionalFields=['priorVariance','driftVariance','meterVariance','rankTolerance','predictions','linear'];
  const base=record(baseRaw,['probes'],optionalFields,'基础混合拟合请求');
  const added=record(addedRaw,['probes'],optionalFields,'新增计量器请求');
  const before=mixedFit(problem,rules,baseRaw);
  const merged={...base,probes:[...(base.probes as unknown[]),...(added.probes as unknown[])]};
  const after=mixedFit(problem,rules,merged);
  need(before.state==='checked'&&after.state==='checked','增量分析需要两次可计算的拟合');

  const lifted=after.parameters.map((tag,i)=>({
    parameter:tag.name,
    wasIdentified:before.dataIdentified[i]??false,
    nowIdentified:after.dataIdentified[i],
  })).filter(v=>!v.wasIdentified&&v.nowIdentified);

  const beforeNulls=before.nullDirections.map(d=>({
    vector:d.vector,
    gained:quadratic(after.information,d.vector)-d.information,
    members:d.members.map(m=>m.name),
  })).filter(d=>d.gained>Math.max(1e-30,largestDiagonal(after.information)*1e-9))
    .map(d=>({vector:d.vector,gainedInformation:d.gained,members:d.members}));

  // 新增的可验证组合：扩展前不可验证、扩展后跨过方差缩减阈值的同一线性方向。
  const beforeByName=new Map(before.candidates.map(c=>[c.label,c.verifiable]));
  const gained=after.candidates.filter(c=>c.verifiable&&beforeByName.get(c.label)===false)
    .map(v=>({label:v.label,information:v.information}));

  const update=after.posterior.map((v,i)=>v-before.posterior[i]);
  return {
    before,after,
    lifted,
    brokenNullDirections:beforeNulls,
    updateDirection:update,
    updateMagnitude:Math.sqrt(sum(update.map(v=>v*v))),
    effectiveCombinationsGained:gained,
  };
}
