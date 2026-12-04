
import type {Problem,SolveRules} from '../domain/problem.js';
import {maximum,need,quantity,record,sum} from '../domain/validate.js';
import {prepare} from '../support/prepare.js';
import {balance} from '../numeric/balance.js';
import {direction,linearRules} from '../numeric/adjoint.js';
import {gramSpectrum} from '../numeric/spectrum.js';
import {probes, type Probe} from './observations.js';

export interface ProbeJacobian {
  rows:{name:string;meter:string;derivative:number[];scale:number}[];
  excluded:string[];
  diagnostics:{feature:string;residual:number|null;visits:number;status:string}[];
  unavailable?:{cause:string;diagnostics?:{feature:string;residual:number|null;visits:number;status:string}[]};
}

// 对每个代价特征做一次线性化方向求解，拼成读数对系数的约束雅可比。
// 行按 1/标准差缩放，与 identify 报告保持同一口径，可直接接入混合模型。
export function probeJacobian(problem:Problem,rules:SolveRules,measures:Probe[],
  options=linearRules()):ProbeJacobian {
  const available=measures.filter(p=>p.measured!==null);
  need(problem.features.length>0,'没有可拟合的代价特征');
  const initial=prepare(problem);
  if (initial.state==='infeasible') throw new Error('边际不可行，无法构建读数雅可比');
  const k=initial.kernel;
  const result=balance(k,rules);
  if (result.status!=='converged') return {
    rows:[],excluded:measures.filter(p=>p.measured===null).map(p=>p.name),
    diagnostics:[],unavailable:{cause:result.status},
  };
  const offsets=new Map(problem.arcs.map((v,i)=>[v.id,i]));
  const observed=available.map(p=>p.arcs.map(id=>offsets.get(id)!));
  const jacobian=available.map(()=>new Array<number>(problem.features.length).fill(0));
  const diagnostics:{feature:string;residual:number|null;visits:number;status:string}[]=[];
  if (result.margins?.underflow) return {
    rows:[],excluded:measures.filter(p=>p.measured===null).map(p=>p.name),
    diagnostics:[],unavailable:{cause:'support-underflow'},
  };
  for (const [j,name] of problem.features.entries()) {
    const moved=direction(k,result,problem.arcs.map(e=>e.feature[j]),options);
    diagnostics.push({feature:name,residual:moved.massResidual,visits:moved.visits,status:moved.status});
    if (!moved.values) {
      return {rows:[],excluded:measures.filter(p=>p.measured===null).map(p=>p.name),
        diagnostics,unavailable:{cause:moved.reason,diagnostics}};
    }
    const values=moved.values;
    for (const [i,group] of observed.entries()) {
      jacobian[i][j]=sum(group.map(e=>values[e]))/Math.sqrt(available[i].variance);
    }
  }
  return {
    rows:available.map((p,i)=>({name:p.name,meter:p.meter,derivative:jacobian[i],scale:Math.sqrt(p.variance)})),
    excluded:measures.filter(p=>p.measured===null).map(p=>p.name),
    diagnostics,
  };
}

export function identification(problem:Problem,rules:SolveRules,raw:unknown) {
  const req=record(raw,['probes'],['linear','rankTolerance','maximumEntries'],'辨识请求');
  const measures=probes(problem,req.probes);
  const options=linearRules(req.linear??{});
  const rankTolerance=quantity(req.rankTolerance??1e-6,1e-12,.1,'秩阈值');
  const max=quantity(req.maximumEntries??20000,1,200000,'雅可比条目上限');
  const available=measures.filter(p=>p.measured!==null);
  need(problem.features.length*available.length<=max,'可比较辨识矩阵超出范围');
  const built=probeJacobian(problem,rules,measures,options);
  const prepared=prepare(problem);
  const sourceHash=prepared.state==='feasible'?prepared.kernel.inputHash:'';
  if (built.unavailable) return {
    state:'unavailable',cause:built.unavailable.cause,
    source:sourceHash,
    rank:null,rows:[],diagnostics:built.unavailable.diagnostics,
  };
  const jacobian=built.rows.map(r=>r.derivative);
  const decomposition=gramSpectrum(jacobian,problem.features.length,rankTolerance);
  return {
    state:decomposition.settled?'checked':'unavailable',
    source:sourceHash,
    features:problem.features,
    rows:built.rows.map(({name,derivative,scale})=>({name,derivative,scale})),
    excluded:built.excluded,
    rank:decomposition.rank,
    decomposition,
    maximumResidual:maximum(built.diagnostics.map(a=>a.residual??0)),
    diagnostics:built.diagnostics,
  };
}
