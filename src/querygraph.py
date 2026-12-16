"""Query-derived semantic contracts. Never read the target reference question."""
import json
import re
from collections import Counter
from functools import lru_cache

from common import digest, js
from rdflib import Variable, URIRef, Literal, BNode, Namespace
from rdflib.paths import Path as RDFPath
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parserutils import CompValue

PREFIXES = {k: Namespace(v) for k, v in dict(
    orkgp='http://orkg.org/orkg/predicate/', orkgc='http://orkg.org/orkg/class/',
    orkg='http://orkg.org/orkg/resource/', orkgr='http://orkg.org/orkg/resource/',
    rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#',
    rdfs='http://www.w3.org/2000/01/rdf-schema#', xsd='http://www.w3.org/2001/XMLSchema#',
    yago='http://yago-knowledge.org/resource/', geo='http://www.opengis.net/ont/geosparql#',
    geof='http://www.opengis.net/def/function/geosparql/',
    y2geor='http://kr.di.uoa.gr/yago2geo/resource/', y2geoo='http://kr.di.uoa.gr/yago2geo/ontology/',
    strdf='http://strdf.di.uoa.gr/ontology#', uom='http://www.opengis.net/def/uom/OGC/1.0/').items()}

def serialize(x):
    if isinstance(x, CompValue):
        return {'node_type': x.name, **{k: serialize(v) for k,v in x.items() if not k.startswith('_')}}
    if isinstance(x, (Variable, URIRef, Literal, BNode, RDFPath)): return x.n3()
    if isinstance(x, dict): return {str(k): serialize(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [serialize(v) for v in x]
    if isinstance(x, set): return sorted((serialize(v) for v in x), key=js)
    if x is None or isinstance(x,(str,int,float,bool)): return x
    return str(x)

@lru_cache(maxsize=12000)
def contract(query):
    if not query.strip(): return {'status':'no_formal_query','instructions':'Use only supplied ontology evidence and answer target.'}
    try:
        namespaces=dict(PREFIXES)
        for prefix in re.findall(r'(?<![\w<])([A-Za-z_]\w*):[A-Za-z_]\w*',query):
            namespaces.setdefault(prefix,Namespace('urn:query-prefix:'+prefix+':'))
        algebra = translateQuery(parseQuery(query), initNs=namespaces).algebra
        tree = serialize(algebra)
        operators = Counter()
        predicates = set()
        roles = {}
        def visit(x):
            if isinstance(x,dict):
                if 'node_type' in x: operators[x['node_type']] += 1
                for triple in x.get('triples',[]):
                    if len(triple)!=3: continue
                    s,p,o=triple; predicates.add(p)
                    for term,role in zip(triple,['subject','predicate','object']):
                        if isinstance(term,str) and term.startswith('?'): roles.setdefault(term,set()).add(role)
                for v in x.values(): visit(v)
            elif isinstance(x,list):
                for v in x: visit(v)
        visit(tree)
        targets=tree.get('PV',[])
        # Full scoped algebra preserves OPTIONAL/UNION/filter placement; no flat conjunction claim.
        return dict(status='parsed', query_type=tree['node_type'], targets=targets,
                    target_roles={t:sorted(roles.get(t,set())) for t in targets},
                    operators=dict(operators), predicates=sorted(predicates), scoped_algebra=tree)
    except Exception as exc:
        return dict(status='parse_failed',error_type=type(exc).__name__,
                    instructions='The original query remains authoritative; no semantic validation claimed.')
