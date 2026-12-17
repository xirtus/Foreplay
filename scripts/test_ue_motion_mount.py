#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Standalone graph regression checks. All examples are synthetic."""
import unittest

from ue_motion_conditions import transitions


def graph():
    def field(name, value):
        return dict(name=name, value=value, type="NameProperty")
    def pin(name, direction, link):
        return dict(id=name, name=name, direction=direction, links=[link])
    return dict(objects=[
        dict(id=1, outer=0, name="start", **{'class':'AnimStateNode'}),
        dict(id=2, outer=0, name="end", **{'class':'AnimStateNode'}),
        dict(id=3, outer=0, properties=[field("BoundGraph", 10)], pins=[
            pin('In',0,[1,'Out']), pin('Out',1,[2,'In'])], **{'class':'AnimStateTransitionNode'}),
        dict(id=4, outer=10, properties=[field('MemberName','Walk')],
             pins=[pin("Walk",1,[5,'bCanEnterTransition'])], **{'class':'K2Node_VariableGet'}),
        dict(id=5, outer=10, pins=[pin('bCanEnterTransition',0,[4,'Walk'])],
             **{'class':'AnimGraphNode_TransitionResult'})])


class Rules(unittest.TestCase):
    def test_bounded_variable_get(self):
        row = next(transitions(graph(), 7))
        self.assertEqual((row['file_id'],row['source'],row['target']), (7,'start','end'))
        self.assertEqual(row['condition'], {'Read':'Walk'})

    def test_unsupported_and_broken_links(self):
        for issue in ('asymmetric','call','external','cycle'):
            root = graph()
            node = root['objects'][3]
            if issue=='asymmetric':
                node['pins'][0]['links']=[]
            if issue=='call':
                node['class']='K2Node_CallFunction'
            if issue=='external':
                node['outer']=12
            if issue=='cycle':
                node['class']='K2Node_Knot'
                node['pins'][0]['links'].append([4,'input'])
                node['pins'].append(dict(id='input',name='input',direction=0,category='bool',links=[[4,'Walk']]))
            row = next(transitions(root,7))
            self.assertIsNone(row['condition'])
            self.assertIn('unsupported',row)


if __name__ == '__main__':
    unittest.main()
