"""Frozen evidence review and adjudication functions."""
from common import js
from engine import parse, question
from scientific_state import RULES, lexical_issues, mutation

def review_messages(r,draft,scientific):
 payload=dict(source=dict(r['input']),draft_question=draft)
 if scientific:
  payload['scientific_obligations']=r['science_state'];payload['controlled_negative']=mutation(r,draft)
  instruction=('Act as a scientific falsifier. Check the draft against the current source, not any past example. '
   'Look for a wrong answer role, unsupported causal/mechanistic strength, changed measurement/unit/condition, lost comparison population or quantifier. '
   'If there is no supported semantic error, copy the draft exactly. Do not rewrite just for style. '
   'A changed question requires at most2 issues, each with rule, source (query or qg_evidence), an exact nonempty source quote, and a precise diagnosis. '
   'When a controlled_negative is given, separately decide whether it violates the source; do not use it as a replacement. '
   'Return JSON {"question":"final question","issues":[{"rule":"target_role","source":"query","quote":"exact source text","diagnosis":"..."}],"control_violates":true}. Question first; keep all fields short.')
 else:
  instruction='Review the draft against the query and scientific evidence. Correct any errors while preserving its answer target. Keep it concise and natural. Return only JSON {"question":"final question"}.'
 return [dict(role='system',content=instruction),dict(role='user',content=js(payload))]

def decide(r,draft,raw,scientific):
 obj=parse(raw);candidate=question(raw);before=lexical_issues(r,draft)
 if not candidate:return draft,dict(accepted=False,reason='empty_review',lexical_before=before)
 if not scientific:return candidate,dict(accepted=candidate!=draft,reason='generic_review',lexical_before=before,lexical_after=lexical_issues(r,candidate))
 if candidate==draft:return draft,dict(accepted=False,reason='unchanged',lexical_before=before)
 issues=obj.get('issues');valid=isinstance(issues,list) and 0<len(issues)<=2
 if valid:
  for issue in issues:
   if not isinstance(issue,dict):valid=False;break
   source=issue.get('source');quote=issue.get('quote');rule=issue.get('rule')
   if source not in ['query','qg_evidence'] or rule not in RULES or not isinstance(quote,str) or len(quote.strip())<4 or quote not in r['input'].get(source,'') or not issue.get('diagnosis'):
    valid=False;break
 control=mutation(r,draft)
 control_pass=not control or obj.get('control_violates') is True
 after=lexical_issues(r,candidate);no_new_errors=set(after)<=set(before)
 accept=valid and control_pass and no_new_errors
 return candidate if accept else draft,dict(accepted=accept,reason='grounded_control_pass' if accept else 'ungrounded_or_failed_control_or_new_error',issues=issues,control=control,control_pass=control_pass,lexical_before=before,lexical_after=after,semantic_status='LLM-and-lexical proxy, not execution proof')
