"""Dataset selection for main experiment runs."""

import logging
import random
from typing import Any, Dict, List, Optional

logger = logging.getLogger("mine")


def filter_data(
    data: List[Dict[str, Any]],
    datatype: Optional[str] = None,
    exclude_case_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Filter data by case_id

    Args:
        data: Original data list, each element contains case_id
        datatype: Dataset type, used to get default exclusion list
        exclude_case_ids: List of case_ids to exclude; if None, gets default based on datatype

    Returns:
        Filtered data list
    """
    DATASET_EXCLUDE_CASE_IDS = {
        "MQuAKE-CF-3k-v2": [35],
    }
    if exclude_case_ids is None:
        exclude_case_ids = DATASET_EXCLUDE_CASE_IDS.get(datatype, [])
    filtered = [
        item for item in data if int(item.get("case_id")) not in exclude_case_ids
    ]
    logger.info(
        f"Data count before filtering: {len(data)}, after filtering: {len(filtered)}"
    )
    return filtered


def shuffle_data(
    data: List[Dict[str, Any]], seed: int = 42, hop: Optional[int] = None
) -> tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    Group by hop count, shuffle within each group, then organize data in round-robin order [2,3,4,2,3,4,...]

    Args:
        data: Original data list
        seed: Random seed, default 42

    Returns:
        tuple: (shuffled data list, hop count group dictionary)
            - Shuffled data organized in round-robin order, e.g. [2-hop, 3-hop, 4-hop, 2-hop, 3-hop, 4-hop, ...]
            - Group dictionary: {2: [2-hop data...], 3: [3-hop data...], 4: [4-hop data...]}
    """
    from collections import defaultdict

    hop_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in data:
        hop_count = len(item.get("new_single_hops", []))
        hop_groups[hop_count].append(item)

    state = random.getstate()
    random.seed(seed)
    for hop_count in hop_groups:
        random.shuffle(hop_groups[hop_count])
    random.setstate(state)

    sorted_hops = sorted(hop_groups.keys())
    result = []
    max_len = max((len(hop_groups[h]) for h in sorted_hops), default=0)
    for i in range(max_len):
        for hop_count in sorted_hops:
            if i < len(hop_groups[hop_count]):
                result.append(hop_groups[hop_count][i])

    logger.info(f"Data shuffled by hop groups in round-robin order, seed: {seed}")
    for hop_count in sorted_hops:
        logger.info(f"  {hop_count}-hop: {len(hop_groups[hop_count])} cases")

    if hop is None:
        logger.info(f"All hops data count: {len(result)} cases, testing all hops")
        return result, dict(hop_groups)

    selected = hop_groups[hop]
    logger.info(f" {hop}-hop data count: {len(selected)}, testing {hop}-hop data")
    return selected, dict(hop_groups)
