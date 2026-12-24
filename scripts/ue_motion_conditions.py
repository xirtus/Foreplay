# SPDX-License-Identifier: GPL-3.0-only
"""Bounded read-only subset of AnimStateTransitionNode binding graphs.

Mirrors UAnimGraphNode_TransitionResult and UAnimStateTransitionNode pin
semantics (AnimGraphNode_TransitionResult.h, AnimStateTransitionNode.h).
Never invokes Blueprint functions. An unsupported call rejects the whole rule.
"""
import math

from ue_city_properties import nested, require, Unsupported

OPS = {"BooleanAND":"All", "BooleanOR":"Any", "Not_PreBool":"Not", "Abs":"Abs",
       "Greater_IntInt":"Greater",
       "EqualEqual_DoubleDouble":"NumberEqual", "Subtract_DoubleDouble":"Subtract",
       "Greater_DoubleDouble":"Greater", "Less_DoubleDouble":"Less",
       "LessEqual_DoubleDouble":"LessEqual", "GreaterEqual_DoubleDouble":"GreaterEqual"}


def props(obj):
    return {p['name']: p.get('value') for p in obj.get('properties', [])}


def constant(pin):
    value = pin['default']
    kind = pin['category']
    if kind == 'bool' and value.lower() in ('true','false'):
        return {'Bool': value.lower() == 'true'}
    if kind in ('byte', 'enum', 'name') and value:
        return {'Name': value}
    if kind in ('real','float','double','int'):
        # FDefaultValueHelper promotes an uninitialized native scalar to zero.
        number = float(value or pin.get('autodefault') or '0')
        require(math.isfinite(number), 'nonfinite')
        return {'Number': number}
    raise Unsupported('pin_type')


def compile_rule(objects, graph, result):
    budget = [256]

    def visit(pin, depth, current=graph):
        require(depth < 24 and budget[0] > 0, 'cycle_or_limit')
        budget[0] -= 1
        if not pin['links']:
            return constant(pin)
        require(len(pin['links']) == 1, 'multi_link')
        target, port = pin['links'][0]
        node = objects[target]
        require(node['outer'] == current, 'external')
        output = next(p for p in node['pins'] if p['id'] == port and p['direction'] == 1)
        require(any(peer == pin['id'] for _,peer in output['links']), 'asymmetric')
        kind = node['class']
        member = next((p.get('value') for p in nested(node) if p['name']=='MemberName'), None)
        inputs = [p for p in node['pins'] if p['direction']==0 and p['category']!='exec']
        require(not any(p['name']=='self' and p['links'] for p in inputs), 'external_member')
        inputs = [p for p in inputs if p['name'] != 'self' and
                  not (p['category']=='None' and p['name']=='ErrorTolerance' and not p['links'])]
        if kind == 'K2Node_VariableGet':
            require(member and (member==output['name'] or output['name'].startswith(member+'_')), 'variable')
            return {'Read': output['name']}
        if kind == 'K2Node_AnimGetter' and member == 'GetInstanceCurrentStateElapsedTime':
            return {'Read': '$elapsed'}
        if kind == 'K2Node_PropertyAccess':
            path = props(node).get('Path')
            require(path and all(isinstance(x,str) for x in path), 'property_path')
            return {'Read': '$property.'+'.'.join(path)}
        if kind in ('K2Node_AnimGetter','K2Node_TransitionRuleGetter'):
            cfg = props(node)
            field = {'GetInstanceAssetPlayerTimeFromEnd':'seconds_left',
                     'GetInstanceAssetPlayerTimeFromEndFraction':'fraction_left',
                     'ETransitionGetter::AnimationAsset_GetTimeFromEndFraction':'fraction_left',
                     'ETransitionGetter::AnimationAsset_GetTimeFromEnd':'seconds_left'}.get(
                         cfg.get('GetterType',member))
            player = cfg.get('SourceNode', cfg.get('AssociatedAnimAssetPlayerNode'))
            if field and player in objects:
                return {'Read': f'$player.{player}.{field}'}
        if kind == 'K2Node_BreakStruct' and len(inputs)==1:
            source = visit(inputs[0],depth+1,current)
            require('Read' in source, 'struct_source')
            return {'Read':source['Read']+'.'+output['name']}
        if kind == 'K2Node_Knot' and len(inputs)==1:
            return visit(inputs[0],depth+1,current)
        if kind=='K2Node_AnimGetter' and member=='WasAnimNotifyNameTriggeredInAnyState':
            arg = next(p for p in inputs if p['name']=='NotifyName')
            require(not arg['links'] and arg['default'], 'dynamic_notify')
            return {'Read':'$notify.'+arg['default']}
        if kind=='K2Node_AnimGetter' and member=='WasAnimNotifyStateActiveInSourceState':
            arg=next(p for p in inputs if p['name']=='AnimNotifyStateType')
            require(not arg['links'] and arg['default_object'], 'notify_state')
            return {'Read':'$source_notify_state.'+str(arg['default_object'])}
        if kind=='K2Node_CallFunction' and member=='GetCurveValue':
            arg=next(p for p in inputs if p['name']=='CurveName')
            require(not arg['links'] and arg['default'],'curve_name')
            return {'Read':'$curve.'+arg['default']}
        if kind=='K2Node_CallArrayFunction' and member=='Array_Contains' and len(inputs)==2:
            require(all(arg['category']=='name' for arg in inputs),'array_type')
            return {'Contains':[visit(p,depth+1,current) for p in inputs]}
        if kind=='K2Node_Select':
            key=next(p for p in inputs if p['name']=='Index')
            choices=[p for p in inputs if p['name']!='Index']
            require(2<=len(choices)<=32 and key['category'] in ('bool','byte','enum','int'),'select')
            mapping={p['name']:visit(p,depth+1,current) for p in choices}
            return {'Choose':[visit(key,depth+1,current),mapping]}
        if kind=='K2Node_Composite' and not inputs:
            cfg=props(node)
            sink=objects[cfg['OutputSourceNode']]
            require(sink['class']=='K2Node_Tunnel' and sink['outer']==cfg['BoundGraph'],'tunnel')
            exit_pin=next(p for p in sink['pins'] if p['name']==output['name'] and p['direction']==0)
            return visit(exit_pin,depth+1,cfg['BoundGraph'])
        if kind=='K2Node_AnimGetter' and member=='GetRelevantAnimTimeRemaining':
            return {'Read':'$relevant.seconds_left'}
        if kind=='K2Node_AnimGetter' and member=='GetInstanceStateWeight':
            return {'Read':'$state.'+str(props(node)['SourceStateNode'])+'.weight'}
        if kind=='K2Node_CallArrayFunction' and member=='Array_Length' and len(inputs)==1:
            array=visit(inputs[0],depth+1,current)
            require('Read' in array,'array_source')
            return {'Read':'$length.'+array['Read']}
        if kind=='K2Node_CallFunction' and member in ('IsCurrentAssetLooping','GetCurrentAssetTimeRemaining'):
            require(len(inputs)==1 and len(inputs[0]['links'])==1,'stack_source')
            converter = objects[inputs[0]['links'][0][0]]
            require(converter['outer']==current and
                    any(p.get('value')=='ConvertToBlendStackNodePure' for p in nested(converter)
                        if p['name']=='MemberName'), 'stack_converter')
            ref=next(p for p in converter['pins'] if p['name']=='Node' and len(p['links'])==1)
            owner=objects[ref['links'][0][0]]
            require(owner['outer']==current and owner['class']=='K2Node_AnimNodeReference','stack_owner')
            return {'Read':'$stack.'+props(owner)['Tag']+
                    ('.looping' if member=='IsCurrentAssetLooping' else '.seconds_left')}
        if kind=='K2Node_CallFunction' and not inputs and member and member not in OPS:
            # Only inline a parameterless local graph with a direct entry to
            # result exec wire. Never infer values from a function's name.
            graphs=[o['id'] for o in objects.values() if o['class']=='EdGraph' and o['name']==member]
            require(len(graphs)==1,'unbound_function')
            sub=graphs[0]
            returns=[o for o in objects.values() if o['outer']==sub and o['class']=='K2Node_FunctionResult']
            require(len(returns)==1,'function_returns')
            wire=next(p for p in returns[0]['pins'] if p['category']=='exec' and len(p['links'])==1)
            entry=objects[wire['links'][0][0]]
            require(entry['class']=='K2Node_FunctionEntry' and entry['outer']==sub,'function_flow')
            ret=next(p for p in returns[0]['pins'] if p['name']==output['name'] and p['direction']==0)
            return visit(ret,depth+1,sub)
        if member=='NotEqual_VectorVector' and len(inputs)==3 and not inputs[1]['links'] and not inputs[1]['default']:
            return {'NonzeroVector':[visit(inputs[0],depth+1,current),visit(inputs[2],depth+1,current)]}
        if member=='NormalizedDeltaRotator' and output['name']=='ReturnValue_Yaw' and len(inputs)==2:
            return {'DeltaYaw':[visit(p,depth+1,current) for p in inputs]}
        if member=='Conv_VectorToRotator' and len(inputs)==1:
            vector=visit(inputs[0],depth+1,current)
            require('Read' in vector,'vector_source')
            return {'Read':'$heading.'+vector['Read']}
        if member=='Dot_VectorVector' and len(inputs)==2:
            return {'Dot':[visit(p,depth+1,current) for p in inputs]}
        if member=='NearlyEqual_FloatFloat' and len(inputs)==3:
            return {'Near':[visit(p,depth+1,current) for p in inputs]}
        if member=='MapRangeClamped' and len(inputs)==5:
            return {'MapClamped':[visit(p,depth+1,current) for p in inputs]}
        if member=='InRange_FloatFloat' and len(inputs)==5:
            x,a,b,left,right=(visit(p,depth+1,current) for p in inputs)
            require('Bool' in left and 'Bool' in right,'range_bounds')
            return {'All':[{'GreaterEqual' if left['Bool'] else 'Greater':[x,a]},
                           {'LessEqual' if right['Bool'] else 'Less':[x,b]}]}
        if kind in ('K2Node_EnumEquality','K2Node_EnumInequality'):
            op = 'Equal' if kind=='K2Node_EnumEquality' else 'Different'
        elif kind in ('K2Node_CallFunction','K2Node_CommutativeAssociativeBinaryOperator','K2Node_PromotableOperator') and member in OPS:
            op = OPS[member]
        else:
            raise Unsupported(kind+':'+str(member))
        args = [visit(p,depth+1,current) for p in inputs]
        if op in ('Abs','Not'):
            require(len(args)==1,'arity')
            return {op:args[0]}
        require(len(args)>=2 and (len(args)==2 or op in ('Any','All')), 'arity')
        return {op:args}
    root = next(p for p in result['pins'] if p['name']=='bCanEnterTransition' and p['direction']==0)
    return visit(root,0)


def transitions(row, file_id):
    objects = {obj['id']: obj for obj in row['objects']}
    results = {obj['outer']:obj for obj in objects.values() if obj['class']=='AnimGraphNode_TransitionResult'}
    for obj in objects.values():
        if obj['class'] != 'AnimStateTransitionNode':
            continue
        cfg = props(obj)
        record = dict(file_id=file_id, node=obj['id'], machine=obj['outer'], condition=None)
        for key,out in [('CrossfadeDuration','crossfade'),('BlendMode','blend'),('PriorityOrder','priority')]:
            if cfg.get(key) is not None:
                record[out]=cfg[key]
        try:
            for pin_name, dest in (('In','source'),('Out','target')):
                pin = next(p for p in obj['pins'] if p['name']==pin_name)
                require(len(pin['links'])==1,'endpoints')
                peer = objects[pin['links'][0][0]]
                graph = props(peer).get('BoundGraph')
                record[dest] = objects[graph]['name'] if graph in objects else peer['name']
                record[dest+'_id'] = peer['id']
            graph = cfg['BoundGraph']
            if cfg.get('bAutomaticRuleBasedOnSequencePlayerInState'):
                # Host must supply an eligible asset player and effective
                # transition duration accounting for blend settings.
                duration = cfg.get('AutomaticRuleTriggerTime',-1)
                threshold = {'Number':duration} if duration>=0 else {'Read':'$blend.duration'}
                record['condition'] = {'LessEqual':[{'Read':'$relevant.seconds_left'},threshold]}
            else:
                record['condition'] = compile_rule(objects, graph, results[graph])
        except (Unsupported, KeyError, StopIteration, ValueError) as e:
            record['unsupported'] = str(e) or 'missing_pin'
        yield record
