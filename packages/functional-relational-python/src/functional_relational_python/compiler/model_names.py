"""The names a generated Pydantic model, and the code around it, can use.

Generating Pydantic models is the product, so whether a name works as a model
name, a model field name or a mapping function name is checked here, once, while
compiling. Outputs receive these names already valid, so building identifiers from
them cannot fail.

Clashes that depend on where the output puts things (two models of one name in a
module, a model named like an import) are not checked here: the outputs own them.
"""

import keyword
import re
from collections.abc import Mapping

import pydantic
from safe_result import Err, Ok, Result

from functional_relational_python.entity_graph.entity_graph import FieldName
from functional_relational_python.pipeline import ir
from functional_relational_python.pipeline.unions import UnionName
from functional_relational_python.pipeline.views import ViewName
from functional_relational_python.pipeline.write_models import DefinitionName
from functional_relational_python.support.diagnostic import (
    Diagnostic,
    DiagnosticMessage,
    DiagnosticsError,
)
from functional_relational_python.support.identifier import Identifier


class InvalidModelName(pydantic.BaseModel, Diagnostic, frozen=True):
    """A View's or WriteModel's name cannot be used as a class name."""

    view: DefinitionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the name is not a valid Python class name."
        )


class InvalidUnionName(pydantic.BaseModel, Diagnostic, frozen=True):
    """A Union's name cannot be used as a class name."""

    view: UnionName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: the name is not a valid Python class name."
        )


class CandidateName(pydantic.RootModel[str], frozen=True):
    """A name that was derived for something, before it is known to be valid."""

    @staticmethod
    def fake() -> CandidateName:
        return CandidateName("department")

    def singular(self) -> CandidateName:
        """This name, in snake_case, in the singular: undoes `plural`, so
        `categories` is `category`, `boxes` is `box`, and `ads` is `ad`. A name
        that is not plural is kept: `staff` is `staff`.

        `plural` gives some names the same plural, e.g. `ties` for `tie` and
        `ty`, and `singular` picks the one `plural` would give it by its first
        rule: `ty`."""
        name = self.root
        if re.search(r"[^aeiou_]ies$", name):
            return CandidateName(f"{name[:-3]}y")
        if re.search(r"(s|x|z|ch|sh)es$", name):
            return CandidateName(name[:-2])
        if name.endswith("s"):
            return CandidateName(name[:-1])
        return self

    def pascal_case(self) -> CandidateName:
        """This name, in snake_case, in PascalCase: `head_office` is
        `HeadOffice`."""
        return CandidateName(
            "".join(part[:1].upper() + part[1:] for part in self.root.split("_"))
        )

    def plural(self) -> CandidateName:
        """This name, in snake_case, in the plural: `category` is `categories`,
        `box` is `boxes`, `ad` is `ads`, and `day` is `days`."""
        name = self.root
        if re.search(r"[^aeiou_]y$", name):
            return CandidateName(f"{name[:-1]}ies")
        if re.search(r"(s|x|z|ch|sh)$", name):
            return CandidateName(f"{name}es")
        return CandidateName(f"{name}s")


class InvalidNestedModelName(pydantic.BaseModel, Diagnostic, frozen=True):
    """The model of a resolved field with a nested pipeline would get a name that
    is not a valid class name. `step` is the step that created it."""

    view: DefinitionName
    field: FieldName
    name: CandidateName
    step: ir.CreatingStep

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}.{self.field.root}: the nested model would be named "
            f"'{self.name.root}', which is not a valid Python class name. Set "
            f"model_name= on {self.step.root}."
        )


class InvalidFieldName(pydantic.BaseModel, Diagnostic, frozen=True):
    """A rename or resolve gives a field a name no generated model field can have."""

    view: DefinitionName
    from_model: ir.FromModelName
    field: FieldName

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.view.root}: '{self.field.root}' cannot be a field name. A field "
            "name is a Python identifier that is not a keyword, does not start with "
            "'_', and is not an attribute of pydantic.BaseModel."
        )


type ModelNameDiagnostic = InvalidModelName | InvalidNestedModelName


class ModelName(pydantic.RootModel[str], frozen=True):
    """A valid class name for a generated model, e.g. `CompanySummary`."""

    @pydantic.field_validator("root")
    @classmethod
    def _identifier(cls, root: str) -> str:
        return Identifier(root).root

    @staticmethod
    def fake() -> ModelName:
        return ModelName("CompanySummary")

    def identifier(self) -> Identifier:
        """The name as a plain Identifier, e.g. for a Symbol's qualified name."""
        return Identifier(self.root)


class FunctionName(pydantic.RootModel[str], frozen=True):
    """A valid name for the function mapping a View's from_model to its model."""

    @pydantic.field_validator("root")
    @classmethod
    def _identifier(cls, root: str) -> str:
        return Identifier(root).root

    @staticmethod
    def fake() -> FunctionName:
        return FunctionName("company_summary")

    @staticmethod
    def of(model: ModelName) -> FunctionName:
        """The model's name in snake_case: `CompanyPublic` is `company_public`.

        A keyword gets a trailing underscore, as PEP 8 suggests: `Class` is
        `class_`.
        """
        snake = PascalCase(model.root).snake_case().root
        return FunctionName(f"{snake}_" if keyword.iskeyword(snake) else snake)


class PascalCase(pydantic.RootModel[str], frozen=True):
    """A class-style name, such as a View's or an Entity's."""

    def snake_case(self) -> CandidateName:
        """`CompanyPublic` is `company_public`."""
        return CandidateName(re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", self.root).lower())


class ModelNames(pydantic.BaseModel, frozen=True):
    """A generated model's name, and the names of the models nested in it.

    `nested` has an entry for each NestedField of the model's Relation. A nested
    model is generated as a class nested in its parent's, so whether its name
    clashes depends on its siblings and on the names its parent's fields use,
    which the outputs check.
    """

    name: ModelName
    nested: Mapping[FieldName, ModelNames]

    def nested_in(self, field: ir.NestedField) -> ModelNames:
        return self.nested[field.name]

    @staticmethod
    def nested_name(field: ir.NestedField) -> CandidateName:
        """The name of the model `field` is typed by: the `model_name` given to
        the step creating it, or else the field's name in PascalCase, in the
        singular for a SortedSequence. `department` is `Department`, and `ads`
        is `Ad`; a SortedSequence named as `reverse` names it is named after its
        Entity, so `purchases` of `Purchase` is `Purchase`."""
        match field.model_name:
            case ir.NestedModelName() as given:
                return CandidateName(given.root)
            case ir.DefaultModelName():
                pass
            case name_of:
                return CandidateName(name_of(field.name).root)
        name = CandidateName(field.name.root)
        match field.value:
            case ir.CollectionLookup() as found:
                entity = found.entity().__name__
                # A field `reverse` named is the Entity's name in the plural, which
                # `singular` cannot always undo: `purchases` is not `purchas`.
                if PascalCase(entity).snake_case().plural() == name:
                    return CandidateName(entity)
                return name.singular().pascal_case()
            case ir.Lookup() | ir.ReverseLookup() | ir.ChainedLookup():
                return name.pascal_case()

    @staticmethod
    def of(
        view: DefinitionName, name: ModelName, relation: ir.Relation
    ) -> Result[ModelNames, DiagnosticsError[InvalidNestedModelName]]:
        """The names of `relation`'s model, called `name`, and its nested models."""
        nested: dict[FieldName, ModelNames] = {}
        reported: list[InvalidNestedModelName] = []
        for field in relation.fields:
            match field:
                case ir.Field():
                    continue
                case ir.NestedField(relation=nested_relation):
                    pass
            candidate = ModelNames.nested_name(field)
            match Identifier.of(candidate):
                case Ok():
                    pass
                case Err():
                    reported.append(
                        InvalidNestedModelName(
                            view=view, field=field.name, name=candidate, step=field.step
                        )
                    )
                    continue
            match ModelNames.of(view, ModelName(candidate.root), nested_relation):
                case Ok(names):
                    nested[field.name] = names
                case Err(error):
                    reported.extend(error.diagnostics)
        return DiagnosticsError.or_ok(
            reported, lambda: ModelNames(name=name, nested=nested)
        )

    @staticmethod
    def check(
        definition: DefinitionName, relation: ir.Relation
    ) -> Result[ModelNames, DiagnosticsError[ModelNameDiagnostic]]:
        """The names of the models generated for `definition`, a View or a
        WriteModel whose Relation is `relation`, or every reason they cannot be
        used."""
        match ModelNames.model_name(definition):
            case Err(error):
                return Err(DiagnosticsError(error.diagnostics))
            case Ok(model):
                pass
        match ModelNames.of(definition, model, relation):
            case Err(error):
                return Err(DiagnosticsError(error.diagnostics))
            case Ok(names):
                return Ok(names)

    @staticmethod
    def name_diagnostics(definition: DefinitionName) -> tuple[InvalidModelName, ...]:
        """What is wrong with the names taken from the definition's name alone.

        For a View or WriteModel that did not compile, whose nested models are
        unknown.
        """
        match ModelNames.model_name(definition):
            case Err(error):
                return error.diagnostics
            case Ok(_):
                return ()

    @staticmethod
    def model_name(
        definition: DefinitionName,
    ) -> Result[ModelName, DiagnosticsError[InvalidModelName]]:
        """The name of a View's or WriteModel's model: its own name. Every rule that
        name must follow is checked here."""
        reported: list[InvalidModelName] = []
        if isinstance(Identifier.of(definition), Err):
            reported.append(InvalidModelName(view=definition))
        return DiagnosticsError.or_ok(reported, lambda: ModelName(definition.root))


class ViewModelNames(pydantic.BaseModel, frozen=True):
    """Every name the code generated for one View uses: its models' and its
    mapping function's."""

    model: ModelNames
    function: FunctionName

    @staticmethod
    def check(
        view: ViewName, relation: ir.Relation
    ) -> Result[ViewModelNames, DiagnosticsError[ModelNameDiagnostic]]:
        """The names of the code generated for `view`, whose Relation is
        `relation`, or every reason they cannot be used."""
        match ModelNames.check(view, relation):
            case Err(error):
                return Err(error)
            case Ok(names):
                return Ok(
                    ViewModelNames(model=names, function=FunctionName.of(names.name))
                )

    @staticmethod
    def check_field(
        view: DefinitionName, from_model: ir.FromModelName, name: FieldName
    ) -> tuple[InvalidFieldName, ...]:
        """Reports `name` unless a generated model can have a field of that name."""
        if (
            isinstance(Identifier.of(name), Ok)
            and not name.root.startswith("_")
            and not hasattr(pydantic.BaseModel, name.root)
        ):
            return ()
        return (InvalidFieldName(view=view, from_model=from_model, field=name),)


class UnionModelNames(pydantic.BaseModel, frozen=True):
    """Every name the code generated for one Union uses: its model's, a `type`
    alias, and its mapping function's."""

    model: ModelName
    function: FunctionName

    @staticmethod
    def check(
        union: UnionName,
    ) -> Result[UnionModelNames, DiagnosticsError[InvalidUnionName]]:
        """The names of the code generated for `union`, or why they cannot be
        used."""
        match Identifier.of(union):
            case Ok(identifier):
                model = ModelName(identifier.root)
                return Ok(UnionModelNames(model=model, function=FunctionName.of(model)))
            case Err():
                return Err(DiagnosticsError((InvalidUnionName(view=union),)))
