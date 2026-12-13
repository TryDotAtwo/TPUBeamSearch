"""Host byte oracle from original requests; no production routing helpers."""
import numpy as np


def fixtures():
    """Runtime inputs for eight ranks; invalid tails are deliberately poisoned."""
    names=('empty','self','cycle','one_to_all','all_to_one','uneven',
           'materialization_error','receive_error','bad_rank','reserved','recovery')
    for case_id,name in enumerate(names):
        requests=np.full((8,4,2048),0xffffffff,np.uint32)
        wire=np.empty((8,2048,128),np.uint8)
        control=np.zeros((8,2,128),np.uint32)
        validation=np.zeros((8,2,128),np.uint32)
        for source in range(8):
            values=np.arange(2048*128,dtype=np.uint32).reshape(2048,128)
            wire[source]=((values//7+values%13+source*29+case_id*17)%256).astype(np.uint8)
            cursor=0
            for destination in range(8):
                if name=='empty':
                    count=0
                elif name=='self':
                    count=129 if destination==source else 0
                elif name=='cycle':
                    count=129 if destination==(source+1)%8 else 0
                elif name=='one_to_all':
                    count=129 if source==3 else 0
                elif name=='all_to_one':
                    count=129 if destination==5 else 0
                else:
                    count=(0,1,127,128,129)[(source+destination)%5]
                for slot in range(cursor,cursor+count):
                    requests[source,:,slot]=(slot,0,slot,destination | ((slot%24)<<16))
                cursor+=count
            control[source,0,0]=cursor
            # Move records and bytes together; do not pre-group the input that
            # is intended to validate device grouping and stable ordering.
            order=np.random.default_rng(4200+case_id*8+source).permutation(cursor)
            requests[source,:,:cursor]=requests[source,:,:cursor][:,order]
            wire[source,:cursor]=wire[source,:cursor][order]
        if name=='materialization_error':
            validation[2,0,0]=1
        elif name=='receive_error':
            control[2,1,0]=1
        elif name=='bad_rank':
            requests[2,3,0]=8
        elif name=='reserved':
            requests[2,3,0]|=np.uint32(1<<24)
        yield name,(wire,requests,control,validation)


def focused_four_rank_fixtures():
    """One asymmetric 4-rank route control plus its collective-error twin."""
    rank_count, capacity = 4, 2048
    requests = np.full((rank_count, 4, capacity), 0xffffffff, np.uint32)
    wire = np.zeros((rank_count, capacity, 128), np.uint8)
    control = np.zeros((rank_count, 2, 128), np.uint32)
    validation = np.zeros((rank_count, 2, 128), np.uint32)
    source_counts = (129, 256, 0, 256)

    for source, live_count in enumerate(source_counts):
        control[source, 0, 0] = live_count
        for slot in range(live_count):
            if source == 0:
                destination = 1 if slot % 2 == 0 else 3
            elif source == 1:
                destination = 3
            else:
                destination = 1
            parent_tag = (source * 37 + slot * 11) & 0xff
            requests[source, 0, slot] = np.uint32(slot)
            requests[source, 1, slot] = np.uint32(source * 4096 + slot)
            requests[source, 2, slot] = np.uint32((source << 24) | slot)
            requests[source, 3, slot] = np.uint32(
                destination | (parent_tag << 16))
            byte_index = np.arange(128, dtype=np.uint32)
            wire[source, slot] = (
                source * 31 + slot * 7 + byte_index * 13
            ).astype(np.uint8)
            group_index = np.arange(32, dtype=np.uint32)
            lane_two_tags = 1 + ((source * 53 + slot * 7 + group_index * 11) % 255)
            wire[source, slot, 2::4] = lane_two_tags.astype(np.uint8)

    yield "asymmetric", (wire, requests, control, validation)

    bad_requests = requests.copy()
    bad_requests[3, 3, 17] = np.uint32(4 | (0x6d << 16))
    yield "invalid_route", (wire.copy(), bad_requests, control.copy(),
                              validation.copy())


def publication_fixtures():
    """Valid response corpus with destination-local indices; host fixture only.

    Existing shuffled byte-routing fixtures remain unchanged. Assign targets
    from original request destinations, independently of device grouping.
    This does not generate history or establish publication/drain correctness.
    """
    for name,inputs in fixtures():
        if name in ('materialization_error','receive_error','bad_rank','reserved'):
            continue
        wire,requests,control,validation=inputs
        destination_counts=np.zeros(8,np.uint32)
        for source in range(8):
            for slot in range(int(control[source,0,0])):
                destination=int(requests[source,3,slot]) & 65535
                target=int(destination_counts[destination])
                wire[source,slot,120:124]=np.frombuffer(target.to_bytes(4,'little'),dtype=np.uint8)
                wire[source,slot,124:]=255
                destination_counts[destination]+=1
        yield name,(wire,requests,control,validation),destination_counts


def expected_epoch(wire,requests,counts,errors,epoch):
    ranks,capacity,width=wire.shape
    result=np.zeros((ranks,128*ranks,width),np.uint8)
    status=np.zeros((ranks,2,128),np.uint32)
    bad=bool(np.any(errors) or np.any(counts>capacity))
    for source in range(ranks):
        for slot in range(min(int(counts[source]),capacity)):
            route=int(requests[source,3,slot])
            bad |= (route & 65535)>=ranks or (route>>24)!=0
    if bad:
        status[:,1,0]=1
        return result,status
    for destination in range(ranks):
        cursor=0
        for source in range(ranks):
            slots=[slot for slot in range(int(counts[source]))
                   if int(requests[source,3,slot]) & 65535 == destination]
            selected=slots[128*epoch:128*(epoch+1)]
            for slot in selected:
                result[destination,cursor]=wire[source,slot]
                cursor+=1
        status[destination,0,0]=cursor
    return result,status
