"""Prepare the SBML model and compile it to JAX with ``sbmlode``.

Three things are added to the model before the code is generated:

* every reaction's rate law is multiplied by a new constant ``ude_mult_<id>`` (value 1),
  which is where the correction enters;
* each PEtab observable and noise formula becomes an assigned value, so that the
  same generated code evaluates it; a PEtab parameter such a formula names that the
  SBML does not define (an estimated noise ``sigma_<modality>``) becomes a constant
  SBML parameter with its fitted ``nominalValue``;
* "recording" events (they store a value at a fixed time, used only by observables)
  are taken out and replayed after the solve.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from pathlib import Path

import libsbml
import numpy as np
import pandas as pd
import sbmlode

from phoskintime_ude.petab import PEtabProblem, UnsupportedModel

MULTIPLIER = "ude_mult_"
OBSERVABLE = "ude_obs_"
NOISE = "ude_noise_"
RECORD = "ude_rec_"


@dataclass(frozen=True)
class Recording:
    """``target := value of source`` from ``time`` on."""

    time: float
    target: str
    source: str


@dataclass(frozen=True)
class Compiled:
    """The generated module and what was added to the model."""

    module: types.ModuleType
    reactions: tuple[str, ...]
    reaction_names: tuple[str, ...]
    recordings: tuple[Recording, ...]


def _formula(text: str, where: str) -> libsbml.ASTNode:
    settings = libsbml.L3ParserSettings()
    settings.setParseLog(libsbml.L3P_PARSE_LOG_AS_LN)
    node = libsbml.parseL3FormulaWithSettings(str(text), settings)
    if node is None:
        raise UnsupportedModel(f"{where}: cannot parse {text!r}: {libsbml.getLastParseL3Error()}")
    return node


def _names(node: libsbml.ASTNode | None) -> set[str]:
    if node is None:
        return set()
    found = {node.getName()} if node.getType() == libsbml.AST_NAME else set()
    for i in range(node.getNumChildren()):
        found |= _names(node.getChild(i))
    return found


def _assign(model: libsbml.Model, symbol: str, node: libsbml.ASTNode) -> None:
    parameter = model.createParameter()
    parameter.setId(symbol)
    parameter.setConstant(False)
    rule = model.createAssignmentRule()
    rule.setVariable(symbol)
    rule.setMath(node)


def _local_names(model: libsbml.Model) -> set[str]:
    """The names ``sbmlode`` gives the reactions' local parameters: ``<reaction>_<id>``."""
    return {
        f"{reaction.getId()}_{parameter.getId()}"
        for reaction in model.getListOfReactions()
        if reaction.getKineticLaw() is not None
        for parameter in reaction.getKineticLaw().getListOfLocalParameters()
    }


def _defined(model: libsbml.Model, name: str, local: set[str]) -> bool:
    """``name`` is a symbol of the generated model: a global SBML symbol, or a local
    parameter under the name ``sbmlode`` gives it (a local parameter's own id is not
    visible outside its reaction)."""
    element = model.getElementBySId(name)
    if element is not None and element.getTypeCode() != libsbml.SBML_LOCAL_PARAMETER:
        return True
    return name in local


def _bind_parameters(
    model: libsbml.Model,
    parameters: pd.DataFrame,
    node: libsbml.ASTNode,
    where: str,
    local: set[str],
) -> None:
    """Add the PEtab parameters ``node`` names that the model does not define, as constant
    parameters with their fitted ``nominalValue``; refuse any other unknown name."""
    for name in sorted(_names(node)):
        if _defined(model, name, local):
            continue
        if name not in parameters.index:
            raise UnsupportedModel(
                f"{where}: {name!r} is neither a symbol of the SBML model nor a PEtab parameter"
            )
        text = parameters.loc[name, "nominalValue"]
        try:
            value = float(text)
        except (TypeError, ValueError):
            value = float("nan")
        if not np.isfinite(value):
            raise UnsupportedModel(
                f"{where}: PEtab parameter {name!r} has no finite nominalValue ({text!r})"
            )
        parameter = model.createParameter()
        parameter.setId(name)
        parameter.setValue(value)
        parameter.setConstant(True)


def _take_recording_events(model: libsbml.Model) -> list[Recording]:
    """Remove events of the form ``time >= T: target := expression``."""
    # symbols the dynamics read: an event must not change any of them
    used: set[str] = set()
    for reaction in model.getListOfReactions():
        used |= _names(reaction.getKineticLaw().getMath())
    for rule in model.getListOfRules():
        used |= _names(rule.getMath())

    recordings: list[Recording] = []
    for index in reversed(range(model.getNumEvents())):
        event = model.getEvent(index)
        trigger = event.getTrigger().getMath()
        simple = (
            event.getDelay() is None
            and trigger.getType() in (libsbml.AST_RELATIONAL_GEQ, libsbml.AST_RELATIONAL_GT)
            and trigger.getChild(0).getType() == libsbml.AST_NAME_TIME
            and trigger.getChild(1).isNumber()
        )
        if not simple:
            raise UnsupportedModel(f"event {event.getId()!r}: only 'time >= number' is supported")
        time = trigger.getChild(1).getValue()
        for assignment in event.getListOfEventAssignments():
            target = assignment.getVariable()
            if target in used or model.getParameter(target) is None:
                raise UnsupportedModel(
                    f"event {event.getId()!r} changes {target!r}, which affects the dynamics"
                )
            source = f"{RECORD}{target}"
            _assign(model, source, assignment.getMath().deepCopy())
            model.getParameter(target).setConstant(True)
            recordings.append(Recording(time, target, source))
        model.removeEvent(index)
    return recordings


def prepare(problem: PEtabProblem) -> tuple[str, list[str], list[str], list[Recording]]:
    """Return the rewritten SBML, the reaction ids and names, and the recordings."""
    doc = libsbml.readSBMLFromFile(str(problem.sbml_path))
    model = doc.getModel()
    if model is None:
        raise UnsupportedModel(f"no SBML model in {problem.sbml_path}")
    recordings = _take_recording_events(model)

    reactions, names = [], []
    for reaction in model.getListOfReactions():
        law = reaction.getKineticLaw()
        if law is None or law.getMath() is None:
            raise UnsupportedModel(f"reaction {reaction.getId()!r} has no rate law")
        symbol = MULTIPLIER + reaction.getId()
        parameter = model.createParameter()
        parameter.setId(symbol)
        parameter.setValue(1.0)
        parameter.setConstant(True)
        product = libsbml.ASTNode(libsbml.AST_TIMES)
        product.addChild(law.getMath().deepCopy())
        factor = libsbml.ASTNode(libsbml.AST_NAME)
        factor.setName(symbol)
        product.addChild(factor)
        law.setMath(product)
        reactions.append(reaction.getId())
        names.append(reaction.getName() or reaction.getId())

    local = _local_names(model)
    for observable, row in problem.observables.iterrows():
        for prefix, column in ((OBSERVABLE, "observableFormula"), (NOISE, "noiseFormula")):
            node = _formula(row[column], observable)
            _bind_parameters(model, problem.parameters, node, f"{observable} {column}", local)
            _assign(model, prefix + observable, node)
    return libsbml.writeSBMLToString(doc), reactions, names, recordings


def compile_problem(problem: PEtabProblem) -> Compiled:
    """Generate and execute the JAX code of a prepared model.

    This runs Python generated from the SBML file: only load models you trust.
    """
    text, reactions, names, recordings = prepare(problem)
    system = sbmlode.OdeSystem.from_sbml(libsbml.readSBMLFromString(text))
    if system.unsupported:
        raise UnsupportedModel(f"sbmlode cannot translate: {system.unsupported[:5]}")
    if system.events:
        raise UnsupportedModel("the model still has events")
    code = sbmlode.render(system, "diffrax")
    module = types.ModuleType(f"phoskintime_ude_model_{abs(hash(code))}")
    exec(compile(code, str(Path(problem.sbml_path).name) + ".py", "exec"), module.__dict__)
    return Compiled(module, tuple(reactions), tuple(names), tuple(recordings))
