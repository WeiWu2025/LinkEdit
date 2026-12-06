import json
import unittest

from graph_crawler.dynamic_cove import RECOVERY_PROTOCOL, DynamicCoveResponse, DynamicCoveVerifier


class EvidenceTests(unittest.TestCase):
    def test_open_templates_are_shared_only_within_the_same_relation(self):
        question_templates = {
            "is a type of": "What type of work is {subject}?",
            "was written in": "In which language was {subject} written?",
        }
        requested_relations = []
        decisions = []

        def call(stage, payload):
            if stage == "templates":
                relation = payload["relation"]
                requested_relations.append(relation)
                data = {"answer_slot": "object", "open": question_templates[relation],
                        "specific": "Is it true that {subject} {relation} {object}?"}
            elif stage == "answer" and payload["question_kind"] == "open":
                answer = "Tamil" if "language" in payload["question"] else "epic"
                data = {"answer": answer}
            elif stage == "answer":
                data = {"answer": "The statement expresses the fact.", "claim_truth": "true"}
            else:
                decisions.append(payload)
                data = {"reason": "Open answer received.", "evidence": "insufficient"}
            return DynamicCoveResponse(str(len(requested_relations) + len(decisions)), data, "{}")

        verifier = DynamicCoveVerifier({"direction": "outgoing"}, call, RECOVERY_PROTOCOL)
        for index, (subject, relation, object_) in enumerate((
            ("Silappatikaram", "is a type of", "epic poem"),
            ("Silappatikaram", "was written in", "Tamil"),
            ("Manimekalai", "was written in", "Tamil"),
        )):
            outcome, details = verifier.verify(dict(candidate_id=f"c{index}", subject=subject,
                                                    relation=relation, object=object_))
            self.assertEqual(outcome, "supported")
            self.assertEqual(details["calls"][0]["input"]["relation"], relation)

        self.assertEqual(requested_relations, ["is a type of", "was written in"])
        self.assertEqual([call["open_qa"]["text"] for call in decisions], [
            "What type of work is Silappatikaram?",
            "In which language was Silappatikaram written?",
            "In which language was Manimekalai written?",
        ])

    def test_repairs_a_question_that_exposes_the_answer(self):
        requests = []

        def call(stage, payload):
            requests.append((stage, payload))
            if stage == "templates":
                data = {"answer_slot": "object", "open": "In which city is {subject}?",
                        "specific": "Is it true that {subject} {relation} {object}?"}
                if payload.get("repair"):
                    self.assertEqual(payload["answer_slot"], "subject")
                    data.update(answer_slot="subject", open="Which universities are in {object}?")
            elif stage == "answer":
                data = ({"answer": "University of Oxford"} if payload["question_kind"] == "open"
                        else {"answer": "Yes, that is its location.", "claim_truth": "true"})
            else:
                data = {"reason": "The open answer names the candidate subject.", "evidence": "supports_fact"}
            return DynamicCoveResponse(str(len(requests)), data, json.dumps(data))

        fact = {"candidate_id": "x", "subject": "University of Oxford", "relation": "is located in city",
                "object": "Oxford"}
        outcome, details = DynamicCoveVerifier({}, call).verify(fact)
        self.assertEqual(outcome, "supported")
        self.assertEqual(details["question_repair"], "overlapping_endpoint_names")
        self.assertEqual([r[0] for r in requests], ["templates", "templates", "answer", "answer", "decision"])
        self.assertEqual(requests[2][1]["question"], "Which universities are in Oxford?")

    def verify(self, evidence="wrong_question", truth="true", opened="Where was {subject} born?"):
        stages = []

        def call(stage, payload):
            stages.append((stage, payload))
            if stage == "templates":
                data = {"answer_slot": "object", "open": opened,
                        "specific": "Is it true that {subject} {relation} {object}?"}
            elif stage == "answer":
                data = ({"answer": "City B"}
                        if payload["question_kind"] == "open"
                        else {"answer": "My answer follows the named claim.", "claim_truth": truth})
            else:
                data = {"reason": "An assessment of the open answer.", "evidence": evidence}
            return DynamicCoveResponse(str(len(stages)), data, json.dumps(data))

        fact = {"candidate_id": "c1", "subject": "Person A", "relation": "was born in", "object": "City B"}
        result = DynamicCoveVerifier({}, call).verify(fact)
        return result, stages

    def test_independent_answers_and_non_evidence_cannot_veto(self):
        (outcome, details), calls = self.verify()
        self.assertEqual(outcome, "supported")
        self.assertEqual(details["open_answer_label"], "not sure")
        self.assertEqual([stage for stage, _ in calls], ["templates", "answer", "answer", "decision"])
        self.assertNotIn("City B", calls[1][1]["question"])
        self.assertEqual(set(calls[-1][1]), {"candidate", "open_qa"})
        self.assertNotIn("My answer", str(calls[-1][1]))

    def test_denial_or_inconclusive_specific_answer(self):
        self.assertEqual(self.verify("explicit_denial")[0][0], "contradicted")
        self.assertEqual(self.verify("exclusive_alternative")[0][0], "contradicted")
        self.assertEqual(self.verify("supports_fact", "uncertain")[0][0], "unclear")
        self.assertEqual(self.verify("supports_fact", "false")[0][0], "contradicted")

    def test_question_cannot_reveal_answer(self):
        for opened in ("Was {subject} born in City B?", "Where was {subject} born in {object}?"):
            (outcome, _), calls = self.verify(opened=opened)
            self.assertEqual(outcome, "unclear")
            self.assertEqual(len(calls), 2)
