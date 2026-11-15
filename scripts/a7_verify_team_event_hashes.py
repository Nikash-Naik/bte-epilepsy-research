#!/usr/bin/env python3
"""Compare all 125 frozen training ZIP members to Sindhya's SHA-256 manifest.

Read-only: no T_k scoring, no model fitting, no threshold selection.
Unknown manifest layouts FAIL CLOSED. Verify report against original Git record.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

DIGEST = re.compile(r'^[0-9a-fA-F]{64}$')
PATIENT = re.compile(r'sub-\d{3}')
PREFIX = 'generic_trainfold_scores/'


def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()


def zip_member_sha(z,member):
    h=hashlib.sha256()
    with z.open(member) as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()


def collect_sha_entries(doc):
    """Support nested maps, per-file objects, and lists; don't guess hashes."""
    found=[]
    pathkeys=('path','file','file_path','filename','name','member','relative_path','source')
    hashkeys=('sha256','sha_256','hash','digest','checksum')
    def visit(node,context):
        if isinstance(node,dict):
            object_path=next((str(node[k]) for k in pathkeys
                              if k in node and isinstance(node[k],str)),None)
            object_sha=next((str(node[k]) for k in hashkeys
                             if k in node and isinstance(node[k],str) and DIGEST.fullmatch(node[k])),None)
            if object_path and object_sha:
                found.append((object_path,object_sha.lower()))
            for k,v in node.items():
                if isinstance(v,str) and DIGEST.fullmatch(v):
                    found.append(('/'.join(context+[str(k)]),v.lower()))
                elif isinstance(v,(dict,list)):
                    visit(v,context+[str(k)])
        elif isinstance(node,list):
            for i,v in enumerate(node):visit(v,context+[str(i)])
    visit(doc,[])
    return found


def map_members(entries, expected_members):
    bymember={}
    unmatched=[]
    for context,digest in entries:
        matches=[]
        for member in expected_members:
            name=member.rsplit('/',1)[-1]
            pid=name.removesuffix('.parquet')
            if (name in context or
                re.search(r'(?<![a-zA-Z0-9])'+re.escape(pid)+r'(?![0-9])',context)):
                matches.append(member)
        if len(matches)==1:
            m=matches[0]
            if m in bymember and bymember[m]!=digest:
                raise ValueError('Conflicting hashes for '+m)
            bymember[m]=digest
        else:
            unmatched.append(context)
    missing=set(expected_members)-set(bymember)
    if missing:
        sample=', '.join(sorted(missing)[:5])
        raise ValueError(f'Manifest parser matched only {len(bymember)}/{len(expected_members)} patient files; '
                         f'missing examples: {sample}. REVIEW JSON schema; do not bypass')
    return bymember


def verify(manifest_path, archive, output_path, pk_path=None):
    if output_path.exists():raise FileExistsError('Refusing to overwrite existing receipt')
    doc=json.loads(manifest_path.read_text())
    entries=collect_sha_entries(doc)
    with ZipFile(archive) as z:
        members=sorted(p for p in z.namelist() if p.startswith(PREFIX) and p.endswith('.parquet'))
        if len(members)!=125 or len(set(members))!=125:
            raise ValueError('Expected exactly 125 archive patient Parquets')
        expected=map_members(entries,members)
        actual={}
        for i,m in enumerate(members,1):
            digest=zip_member_sha(z,m)
            if digest!=expected[m]:
                raise AssertionError(f'Sindhya frozen hash MISMATCH: {m}: actual={digest}; expected={expected[m]}')
            actual[m]=digest
            if i%25==0:print(f'PASS {i}/125 archived patient SHA-256 digests',flush=True)
    extra={}
    if pk_path is not None:
        pk_candidates=[digest for context,digest in entries
            if 'pk_scores_primary_k3_g6.parquet' in context]
        if len(set(pk_candidates))!=1:
            raise ValueError('Could not identify unambiguous primary P_k source hash in team manifest')
        observed=file_sha(pk_path)
        if observed!=pk_candidates[0]:
            raise AssertionError('Primary P_k file hash mismatch; do not use or score')
        extra={'pk_file':pk_path.name,'pk_file_sha256':observed,
               'pk_matches_team_hash':True}
    report={'schema':'A7_SINDHYA_EVENT_INPUT_HASH_BINDING_REVIEW_v1',
            'status':'ALL_125_GENERIC_ZIP_MEMBERS_SHA256_MATCH_TEAM_MANIFEST',
            'team_manifest_sha256':file_sha(manifest_path),
            'archive_sha256':file_sha(archive),
            'verified_generic_member_count':125,
            'generic_member_sha256':actual,
            'protected_Tk_scored':False,
            'warning':'Separate pre-scoring verification; attach SHA of this receipt to A7 checkpoint manifest',
            **extra}
    tmp=output_path.with_name(output_path.name+'.tmp')
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    tmp.replace(output_path)
    print('PASS: 125/125 training-score files match the committed manifest. NO protected T_k scoring.',flush=True)
    print('Audit receipt:',output_path,flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--team-manifest',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--out-report',type=Path,required=True)
    p.add_argument('--pk-source',type=Path)
    a=p.parse_args(argv)
    verify(a.team_manifest,a.archive,a.out_report,a.pk_source)

if __name__=='__main__':main()
