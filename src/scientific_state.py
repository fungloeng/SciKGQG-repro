"""Executable lexical obligations with scoped query provenance, never question gold."""
import re
from urllib.parse import unquote
from querygraph import contract
from common import digest

RULES={
 'target_role':'Ask for exactly the projected scientific object or relation, not its answer value. Entity labels accompanying identifiers are presentation fields, not additional scientific targets.',
 'relation_strength':'Keep relation direction and evidence strength. An association, interaction or expression observation does not establish causality, treatment efficacy or mechanism.',
 'scope':'Preserve conjunction, alternatives, negation and comparison scope. OPTIONAL metadata must not become a mandatory scientific condition.',
 'measurement':'Preserve the requested scientific property and any stated unit or reference state. Do not invent experimental conditions, measurement units or provenance absent from the input.',
 'comparison':'A highest/lowest result requires the corresponding ranking, metric and comparison population. A count is not a list. Preserve threshold direction and units.',
 'scientific_context':'Preserve the research dataset, task, metric, method and experimental comparison named by the query; do not substitute one for another.',
 'open_world':'Missing knowledge in a released graph is not proof of scientific nonexistence. Scope absence to the supplied graph or ontology.',
 'memory_is_not_evidence':'Examples explain how to ask a question. Their organisms, chemicals, cities, measurements and answers are never evidence about this instance.'}

def build(record):
 source=record['input'];q=source['query'];c=contract(q)
 ops=sorted(c.get('operators',{}));roles=c.get('target_roles',{})
 literal=[x for x in re.findall(r'"([^"\n]{3,})"',q) if not x.startswith('http')]
 features={'ask':bool(re.search(r'\bASK\b',q,re.I)), 'count':bool(re.search(r'\bCOUNT\s*\(',q,re.I)),
  'ranking':bool(re.search(r'\bORDER\s+BY\b|\bMAX\s*\(|\bMIN\s*\(',q,re.I)),
  'optional':'LeftJoin' in ops or bool(re.search(r'\bOPTIONAL\b',q,re.I)),
  'measurement':bool(re.search(r'os:has\w+|unit|temperature|concentration|referenceState|hasValue',q,re.I)),
  'association':bool(re.search(r'associat|correlat|interact|expression',unquote(q),re.I)),
  'relation_target':any('predicate' in vs for vs in roles.values()),
  'ontology_only':not bool(q.strip())}
 active=['target_role','memory_is_not_evidence']
 if features['association']:active.append('relation_strength')
 if any(x in ops for x in ['LeftJoin','Union','Minus','Filter']) or features['optional']:active.append('scope')
 if features['measurement']:active.append('measurement')
 if features['ranking'] or features['count']:active.append('comparison')
 if record['dataset']=='sciqa':active.append('scientific_context')
 if features['ontology_only']:active.append('open_world')
 targets=c.get('targets',[])
 clauses=[dict(id='target',kind='target_role',source='query',quote=q[:q.upper().find('WHERE')].strip() if 'WHERE' in q.upper() else q[:120],values=targets,roles=roles)] if q else []
 for i,line in enumerate(q.splitlines()):
  if re.search(r'FILTER|OPTIONAL|ORDER|GROUP|LIMIT|hasReference|unit',line,re.I):clauses.append(dict(id='constraint_'+str(i),kind='scope',source='query',quote=line.strip()))
 return dict(parse_status=c['status'],query_type=c.get('query_type','unknown'),target_variables=targets,target_roles=roles,operators=ops,
  features=features,literals=literal,predicates=[unquote(x) for x in c.get('predicates',[])],
  obligations=clauses,active_rules=active,signature=dict(domain=record['dataset'],query_type=c.get('query_type','unknown'),roles=sorted({x for v in roles.values() for x in v}),operators=ops),
  limits=['No KG execution proof is available.','Answer previews may be incomplete.','Original query/evidence outranks all retrieved examples.'])

def lexical_issues(record,question):
 """High-precision alarms only. No alarm is not a semantic-correctness proof."""
 s=record['science_state'];f=s['features'];q=question.lower();issues=[]
 if not question.strip():issues.append('empty')
 if f['ask'] and not re.match(r'\s*(?:is|are|was|were|does|do|did|has|have|can|could|will|would)\b',q):issues.append('boolean_target')
 if f['association'] and re.search(r'\b(causes?|cures?|caused|cured|causal|causality|therapeutic efficacy)\b',q):issues.append('unsupported_relation_strength')
 if f['relation_target'] and re.match(r'\s*(?:which|what)\s+(?:organ|tissue|gene|disease|drug|condition|protein|biological process|cell|species|entity|entities)\b',q):issues.append('relation_replaced_by_entity_target')
 if not f['ranking'] and re.search(r'\b(highest|lowest|best.performing|top.performing)\b',q):issues.append('unsupported_superlative')
 frequency=re.search(r'\b(most commonly used|most frequent|most common|most popular|least common)\b',q)
 if frequency and not (f['ranking'] or f['count']) and frequency.group() not in record['input']['query'].lower():issues.append('unsupported_frequency_claim')
 head=re.split(r'\bWHERE\b',record['input']['query'],maxsplit=1,flags=re.I)[0]
 if len(s['target_variables'])==1 and re.search(r'\bCOUNT\s*\(',head,re.I) and not re.search(r'\b(how many|number|count)\b',q):issues.append('count_target_replaced_by_list')
 return issues

def compatible(a,b):
 return a['signature']['domain']==b['signature']['domain'] and a['query_type']==b['query_type']

def mutation(record,question):
 """One controlled violation, emitted only where the source supports its opposite."""
 f=record['science_state']['features']
 if f['association'] and re.search(r'\bassociated with\b',question,re.I):
  return dict(kind='relation_strength',question=re.sub(r'\bassociated with\b','proven to cause',question,count=1,flags=re.I),expected='invalid',source_quote=next((x for x in record['input']['qg_evidence'].splitlines() if re.search('associat',x,re.I)),record['input']['query']))
 if f['ask'] and re.match(r'(Is|Are|Does|Do)\b',question):
  return dict(kind='target_role',question='How many matching entities are there: '+question,expected='invalid',source_quote='ASK')
 if f['ranking'] and re.search(r'\b(highest|most|largest|maximum|lowest|least|smallest|minimum)\b',question,re.I):
  pairs={'highest':'lowest','most':'least','largest':'smallest','maximum':'minimum','lowest':'highest','least':'most','smallest':'largest','minimum':'maximum'}
  q=re.sub(r'\b(highest|most|largest|maximum|lowest|least|smallest|minimum)\b',lambda m:pairs[m.group().lower()],question,count=1,flags=re.I)
  return dict(kind='comparison',question=q,expected='opposite_direction',source_quote=record['input']['query'])
 return None
