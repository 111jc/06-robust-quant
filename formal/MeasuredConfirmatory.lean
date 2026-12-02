import RobustQuant

namespace MeasuredConfirmatory
open RobustQuant RobustQuant.Width
set_option maxHeartbeats 16000000
set_option maxRecDepth 100000

def component : Nat → Width → Nat × Nat × Nat
  | 0, .q3 => (52392214, 62689276, 57566778)
  | 0, .q4 => (22016799, 23065209, 23983404)
  | 0, .q6 => (12697752, 12052855, 15715519)
  | 1, .q3 => (52617443, 63639366, 64479037)
  | 1, .q4 => (22166628, 22418051, 28838320)
  | 1, .q6 => (12503700, 13185563, 15695706)
  | 2, .q3 => (73890018, 74058593, 81353211)
  | 2, .q4 => (28368176, 32612691, 33023545)
  | 2, .q6 => (14140160, 14541751, 17449714)
  | 3, .q3 => (96175235, 130431403, 136359897)
  | 3, .q4 => (34455445, 43910862, 47310041)
  | 3, .q6 => (15577563, 15780757, 20945209)
  | 4, .q3 => (146644638, 174214922, 170873638)
  | 4, .q4 => (60787052, 70045875, 70906628)
  | 4, .q6 => (29031799, 35104239, 35190990)
  | 5, .q3 => (133332928, 131387242, 129629082)
  | 5, .q4 => (81814694, 58198077, 87467681)
  | 5, .q6 => (15869724, 10603185, 14948702)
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
end MeasuredConfirmatory
