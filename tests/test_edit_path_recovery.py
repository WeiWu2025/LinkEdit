import unittest

from graph_crawler.dynamic_cove import DynamicCoveResponse
from graph_crawler.path_recovery import extend_edit_paths, has_mixed_path
from graph_crawler.probe import AtomicFact, FactProbeResponse
from graph_crawler.schema import CrawlMetadata, EntityRef, KGEdge, KnowledgeEdit, LocalKnowledgeGraph, RelationRef


class EditPathRecoveryTest(unittest.TestCase):
    def setUp(self):
        author, old, novel = map(EntityRef, ("Author", "Old Work", "New Work"))
        relation = RelationRef("wrote")
        edit = KnowledgeEdit("edit", author, relation, old, novel)
        self.start = KGEdge("new", author, relation, novel, "active", "edit_new", 0)
        self.old = KGEdge("old", author, relation, old, "superseded", "edit_old", 0)
        self.graph = LocalKnowledgeGraph(case_id=1, guidance_mode="edit_only", edits=(edit,),
            edges=(self.start, self.old), evidence=(), probe_count=0, truncated=False,
            truncation_reason=None, metadata=CrawlMetadata("fixture", "fixture", {"fact": "fixture"},
                {"max_probe_calls": 24, "max_nodes": 10, "max_active_edges": 10}))

    def test_retains_verified_extension_and_limits_exclusions_to_current_anchor(self):
        class Prober:
            requests = []
            def enumerate_facts(probe, req):
                probe.requests.append(req)
                if req.frontier.label != "New Work":
                    return FactProbeResponse(req.request_id, (), True, "{}", "fixture", "fixture")
                assert req.superseded_associations == ()
                neighbor = EntityRef("English", coarse_type="language")
                fact = AtomicFact(RelationRef("was written in language"), neighbor,
                                  req.frontier, neighbor, "outgoing")
                return FactProbeResponse(req.request_id, (fact,), False, "{}", "fixture", "fixture")
            def dynamic_cove(probe, req):
                if req.stage == "templates":
                    data = {"answer_slot": "object", "open": "In what language was {subject} written?",
                            "specific": "Is it true that {subject} {relation} {object}?"}
                elif req.stage == "answer" and req.payload["question_kind"] == "open":
                    data = {"answer": "English"}
                elif req.stage == "answer":
                    data = {"answer": "English is the language.", "claim_truth": "true"}
                else:
                    data = {"reason": "The open answer says English.", "evidence": "supports_fact"}
                return DynamicCoveResponse(req.request_id, data, "{}")

        graph, ledger = extend_edit_paths(self.graph, [self.start.to_dict()], Prober())
        self.assertEqual(ledger["state"], "added")
        self.assertEqual(ledger["calls"], 10)
        self.assertEqual(graph.edges[-1].cove_outcome, "supported")
        self.assertTrue(has_mixed_path([edge.to_dict() for edge in graph.edges]))
        self.assertEqual(self.graph.edges, (self.start, self.old))

    def test_does_not_extend_when_a_path_is_already_present(self):
        linked = KGEdge("link", self.start.object, RelationRef("has language"),
                        EntityRef("English"), "active", "llm_probe", 1).to_dict()
        graph, ledger = extend_edit_paths(self.graph, [self.start.to_dict(), linked], None)
        self.assertIs(graph, self.graph)
        self.assertEqual(ledger["calls"], 0)
