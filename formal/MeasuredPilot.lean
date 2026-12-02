import RobustQuant

namespace MeasuredPilot
open RobustQuant RobustQuant.Width
set_option maxHeartbeats 16000000
set_option maxRecDepth 100000

def component : Nat → Width → Nat × Nat × Nat
  | 0, .q3 => (62203945, 58740899, 65409865)
  | 0, .q4 => (23442201, 22598180, 25651476)
  | 0, .q6 => (13328833, 13496222, 15180658)
  | 1, .q3 => (54701876, 57709128, 74259111)
  | 1, .q4 => (23743695, 25171237, 26291477)
  | 1, .q6 => (12757020, 14171030, 15284402)
  | 2, .q3 => (79379241, 79459337, 88753238)
  | 2, .q4 => (29994154, 32852804, 35425954)
  | 2, .q6 => (15392564, 16146688, 15710194)
  | 3, .q3 => (105997260, 125071193, 137505951)
  | 3, .q4 => (36358349, 46644425, 48930191)
  | 3, .q6 => (15751415, 16996454, 21033705)
  | 4, .q3 => (159837180, 180861357, 201151876)
  | 4, .q4 => (66887705, 73003630, 85130485)
  | 4, .q6 => (32200755, 36250583, 54421865)
  | 5, .q3 => (141422318, 124199484, 129184313)
  | 5, .q4 => (81928433, 61941811, 88046924)
  | 5, .q6 => (16683092, 11224610, 13838665)
  | _, _ => (0,0,0)

def footprint : Nat → Width → Nat
  | 0, .q3 => 1351680
  | 0, .q4 => 1769472
  | 0, .q6 => 2580480
  | 1, .q3 => 1351680
  | 1, .q4 => 1769472
  | 1, .q6 => 2580480
  | 2, .q3 => 1351680
  | 2, .q4 => 1769472
  | 2, .q6 => 2580480
  | 3, .q3 => 1351680
  | 3, .q4 => 1769472
  | 3, .q6 => 2580480
  | 4, .q3 => 1351680
  | 4, .q4 => 1769472
  | 4, .q6 => 2580480
  | 5, .q3 => 1351680
  | 5, .q4 => 1769472
  | 5, .q6 => 2580480
  | _, _ => 0

def accumulate : Nat → Plan → Nat × Nat × Nat
  | _, [] => (0,0,0)
  | i, b :: bs =>
    let a := component i b
    let v := accumulate (i+1) bs
    (a.1+v.1, a.2.1+v.2.1, a.2.2+v.2.2)
def loss := accumulate 0
def blockBytes : Nat → Plan → Nat
  | _, [] => 0
  | i, b :: bs => footprint i b + blockBytes (i+1) bs
def cost (p : Plan) : Nat := 37552864 + blockBytes 0 p
def budget : Nat := 49115872
def selected : Plan := [q4, q4, q4, q4, q4, q6]

theorem selected_by_enumeration : solve 6 budget cost (worst loss) = some selected := by decide
theorem optimal : selected.length = 6 ∧ cost selected ≤ budget ∧
    ∀ p, p.length = 6 → cost p ≤ budget → worst loss selected ≤ worst loss p :=
  robust_proxy_optimal selected_by_enumeration
#print axioms selected_by_enumeration
#print axioms optimal
end MeasuredPilot
