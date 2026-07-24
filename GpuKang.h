// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC
//
// Modified: this is no longer a single-target solver. Every kangaroo now starts from a real input public key taken
// from List A or List B ("wild/wild" search for the closest pair between the
// two lists) instead of from an offset derived from one known target. There is
// no more TAME/WILD1/WILD2 split - every kangaroo's private scalar is unknown.
// See GpuKang.cpp for how kangaroo slots are seeded from the two lists.


#pragma once

#include "Ec.h"

#define STATS_WND_SIZE	16

struct EcJMP
{
	EcPoint p;
	EcInt dist;
};

//96bytes size
struct TPointPriv
{
	u64 x[4];
	u64 y[4];
	u64 priv[4];
};

//One input public key this GPU instance may seed a kangaroo slot from.
//origin: bit31 = list (0=A, 1=B), bits0..30 = index of the key within that list.
struct TCandidate
{
	EcPoint p;
	u32 origin;
};

class RCGpuKang
{
private:
	bool StopFlag;
	int Range; //in bits
	int DP; //in bits
	Ec ec;

	u32* DPs_out;
	TKparams Kparams;

	TPointPriv* RndPnts;
	u32* OriginBuf; //host staging buffer for Kparams.KangOrigin, KangCnt entries
	u8* NeedsGenBuf; //host staging buffer for Kparams.NeedsGen, KangCnt entries
	EcJMP* EcJumps1;
	EcJMP* EcJumps2;
	EcJMP* EcJumps3;

	//This GPU's assigned slice of the combined candidate pool (List A ++ List B).
	//Set via SetCandidates() before the worker thread starts. Not owned/copied -
	//the caller (RCKangaroo.cpp) must keep the underlying array alive for the run.
	const TCandidate* Candidates;
	int CandidateCnt;
	int WindowCursor;     //index of the next candidate to seed a fresh window from
	int PrevWindowCursor; //cursor value used for the window that just finished, so its
	                      //evolved state can be scattered back into PersistState by the
	                      //same candidate mapping before it is overwritten
	int WindowRounds;   //how many STEP_CNT-sized kernel rounds to run per window
	                    //before rotating to the next batch of candidates

	//Per-candidate saved kangaroo state (x,y,accumulated distance), so a candidate
	//that rotates out of the active window and later rotates back in RESUMES its
	//walk instead of restarting with a fresh seed. Same math either way (a DP
	//collision only needs both sides to have emitted it at some point) - this just
	//avoids repeatedly throwing away real progress and its KernelGen cost.
	TPointPriv* PersistState; //CandidateCnt entries, owned by this instance
	bool* Seeded;             //CandidateCnt entries: has this candidate ever been seeded?
	bool HaveActiveWindow;    //false until the first LoadNextWindow() call

	int cur_stats_ind;
	int SpeedStats[STATS_WND_SIZE];

	//Saves the currently-active window's evolved kangaroo state back into
	//PersistState (keyed by the candidate mapping used for that window).
	void SaveActiveWindow();
	//Seeds the current KangCnt hardware slots starting at Candidates[WindowCursor]
	//(wrapping around the candidate pool if fewer than KangCnt remain), resuming
	//any candidate that has PersistState from an earlier window, then advances
	//WindowCursor for the next call.
	bool LoadNextWindow();
	void Release();
public:
	int persistingL2CacheMaxSize;
	int CudaIndex; //gpu index in cuda
	int mpCnt;
	int KangCnt;
	bool Failed;
	bool IsOldGpu;

	int CalcKangCnt();
	bool Prepare(int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3);
	void SetCandidates(const TCandidate* candidates, int cnt, int window_rounds);
	void Stop();
	void Execute();

	u32 dbg[256];

	int GetStatsSpeed();
};
