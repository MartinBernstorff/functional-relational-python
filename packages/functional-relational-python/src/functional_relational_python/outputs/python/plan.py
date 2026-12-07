"""Plans the Python output of compiled Views, WriteModels and Unions: what each
generated name refers to.

For each View and WriteModel the plan decides its model's Symbol and the Symbols of
the models nested in it, and for each Union, of Views or of WriteModels, the Symbol
of its model, a `type` alias. For each View and Union of Views, when the layout
asks for them, it also decides its mapping function's Symbol and lookup
parameters. Every problem that depends on where things are generated (a name
bound twice in one module or in one model's class body, a type that cannot be
imported, a module that defines what it would be overwritten with) is found here,
once. The renderers in `models` and `mappings` read the plan and cannot fail.

The compiler has already checked the names themselves (`model_names`).
"""

import dataclasses
import enum
import math
import types
import typing
from collections.abc import Callable, Iterable, Mapping, Sequence

import pydantic
from safe_result import Err, Ok, Result

from functional_relational_python.compiler import compiler, narrowing
from functional_relational_python.compiler.model_names import ModelNames, PascalCase
from functional_relational_python.entity_graph.entity_graph import (
    AnnotationMetadata,
    EntityNode,
    FieldName,
    Optionality,
)
from functional_relational_python.entity_graph.id import OneToOneMarker
from functional_relational_python.entity_graph.sorted_sequence import SortedSequence
from functional_relational_python.outputs.python.symbols import (
    AnnotationText,
    ModulePath,
    PythonString,
    Symbol,
    TypeExpression,
    ValueExpression,
)
from functional_relational_python.pipeline import ir
from functional_relational_python.pipeline.unions import UnionName
from functional_relational_python.pipeline.views import ViewName
from functional_relational_python.pipeline.write_models import (
    DefinitionName,
    WriteModelName,
)
from functional_relational_python.support.diagnostic import (
    Diagnostic,
    DiagnosticMessage,
    DiagnosticsError,
)
from functional_relational_python.support.identifier import Identifier

if typing.TYPE_CHECKING:
    from _typeshed import DataclassInstance

type MetadataValue = object
"""An object a model's from_model writes as an expression: an object after the type in
`Annotated[X, ...]`, a value in one, e.g. the `0` in `Gt(0)`, or a `Literal`
argument."""

type ModuleLayout = Callable[
    [
        compiler.CompiledView
        | compiler.CompiledWriteModel
        | compiler.CompiledUnion
        | compiler.CompiledWriteModelUnion
    ],
    ModulePath,
]
"""Maps each compiled View, WriteModel or Union to the module something of it is
generated into. Only Views and Unions of Views have mapping functions, so a
layout for mappings receives only those."""


type _Placed = (
    compiler.CompiledView
    | compiler.CompiledWriteModel
    | compiler.CompiledUnion
    | compiler.CompiledWriteModelUnion
)
"""Anything a layout places."""


class WithoutMappings(pydantic.BaseModel, frozen=True):
    """Plan models only, without mapping functions."""


class LayoutRole(enum.Enum):
    """What a layout places: models, or mapping functions."""

    MODELS = "models"
    MAPPINGS = "mappings"


class ReturnedText(pydantic.RootModel[str], frozen=True):
    """How a value a layout returned reads in a diagnostic: its `repr`."""

    @staticmethod
    def of(returned: object) -> ReturnedText:
        return ReturnedText(repr(returned))


class NoModuleFromLayout(pydantic.BaseModel, Diagnostic, frozen=True):
    """A layout returned something other than a `ModulePath` for a View, WriteModel
    or Union, e.g. `None` from a layout that does not handle Unions of WriteModels."""

    definition: DefinitionName | UnionName
    role: LayoutRole
    returned: ReturnedText

    @staticmethod
    def check(
        layout: ModuleLayout, role: LayoutRole, compiled: _Placed
    ) -> ModulePath | NoModuleFromLayout:
        """The module `layout` gives `compiled`, or why it gives none."""
        returned: object = layout(compiled)
        if isinstance(returned, ModulePath):
            return returned
        return NoModuleFromLayout(
            definition=compiled.name, role=role, returned=ReturnedText.of(returned)
        )

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.definition.root}: the {self.role.value} layout returned "
            f"{self.returned.root} for it, not a ModulePath. A layout returns a "
            "ModulePath for every View, WriteModel and Union it receives."
        )


class PlacedModels(pydantic.BaseModel, frozen=True):
    """The module a models layout gives each View's, WriteModel's and Union's model,
    checked once, so that every output places the models alike and a layout's
    defects are reported once."""

    modules: Mapping[DefinitionName | UnionName, ModulePath]

    @staticmethod
    def of(
        layout: ModuleLayout, placed: Iterable[_Placed]
    ) -> Result[PlacedModels, DiagnosticsError[NoModuleFromLayout]]:
        """The module of each of `placed`, or every one `layout` gives none."""
        modules: dict[DefinitionName | UnionName, ModulePath] = {}
        unplaced: list[NoModuleFromLayout] = []
        for compiled in placed:
            match NoModuleFromLayout.check(layout, LayoutRole.MODELS, compiled):
                case NoModuleFromLayout() as diagnostic:
                    unplaced.append(diagnostic)
                case module:
                    modules[compiled.name] = module
        return DiagnosticsError.or_ok(unplaced, lambda: PlacedModels(modules=modules))

    @staticmethod
    def of_catalog(
        layout: ModuleLayout, catalog: compiler.CompiledCatalog
    ) -> Result[PlacedModels, DiagnosticsError[NoModuleFromLayout]]:
        """The module of every model of `catalog`."""
        return PlacedModels.of(
            layout,
            (
                *catalog.views,
                *catalog.write_models,
                *catalog.unions,
                *catalog.write_model_unions,
            ),
        )

    def module_of(self, compiled: _Placed) -> ModulePath:
        """The module of a placed definition's model: a layout that gives every
        model the module it was placed in."""
        return self.modules[compiled.name]


class PythonLayout(pydantic.BaseModel, frozen=True):
    """Where each View's and WriteModel's model, and each View's mapping function,
    are generated."""

    models: ModuleLayout
    mappings: ModuleLayout | WithoutMappings

    @staticmethod
    def models_only(models: ModuleLayout) -> PythonLayout:
        return PythonLayout(models=models, mappings=WithoutMappings())

    @staticmethod
    def mappings_into(models: ModuleLayout, mappings: ModulePath) -> PythonLayout:
        """Every View's and Union's mapping function into the one module
        `mappings`."""

        def into(
            _: compiler.CompiledView
            | compiler.CompiledWriteModel
            | compiler.CompiledUnion
            | compiler.CompiledWriteModelUnion,
        ) -> ModulePath:
            return mappings

        return PythonLayout(models=models, mappings=into)

    def model_of(self, compiled: _Placed) -> Symbol | NoModuleFromLayout:
        """The Symbol of a View's, WriteModel's or Union's own model, or why the
        layout gives it no module."""
        match compiled:
            case compiler.CompiledView(names=names):
                name = names.model.name
            case compiler.CompiledWriteModel(names=names):
                name = names.name
            case compiler.CompiledUnion(names=names):
                name = names.model
            case compiler.CompiledWriteModelUnion(model=name):
                pass
        match NoModuleFromLayout.check(self.models, LayoutRole.MODELS, compiled):
            case NoModuleFromLayout() as unplaced:
                return unplaced
            case module:
                return Symbol(module=module, qualname=(name.identifier(),))


class Scope(pydantic.RootModel[str], frozen=True):
    """Where generated source binds names: a module such as `app.views`, a class
    such as `app.views.EmployeeOverview`, or a function such as
    `app.mappings.company_public`."""


class GeneratedIntoDefiningModule(pydantic.BaseModel, Diagnostic, frozen=True):
    """A View's or WriteModel's model, or a View's mapping function, would be
    generated into a module that defines classes it uses, overwriting their
    definitions."""

    view: DefinitionName
    module: ModulePath
    defined: tuple[AnnotationText, ...]

    def describe(self) -> DiagnosticMessage:
        defined = ", ".join(text.root for text in self.defined)
        return DiagnosticMessage(
            f"{self.view.root}: generating into {self.module.root} would overwrite "
            f"the module defining {defined}. Generate into another module."
        )


class _DefinitionsUsed:
    """The classes a View's or WriteModel's model, or a View's mapping function, uses
    that the module it is generated into defines. Generating would overwrite their
    definitions."""

    def __init__(self, view: DefinitionName, module: ModulePath) -> None:
        self.view = view
        self.module = module
        self.defined: set[AnnotationText] = set()

    def use(self, used: type) -> None:
        """Records that `used` is used, whether or not it can be imported."""
        if used.__module__ == self.module.root:
            self.defined.add(AnnotationText(f"{used.__module__}.{used.__qualname__}"))

    def use_symbol(self, used: Symbol) -> None:
        if used.module == self.module:
            self.defined.add(used.describe())

    def diagnostics(self) -> tuple[GeneratedIntoDefiningModule, ...]:
        if not self.defined:
            return ()
        return (
            GeneratedIntoDefiningModule(
                view=self.view,
                module=self.module,
                defined=tuple(sorted(self.defined, key=lambda text: text.root)),
            ),
        )


class UnsupportedAnnotation(pydantic.BaseModel, Diagnostic, frozen=True):
    """A field's type, or a type argument of the base, has a form the generator
    cannot write out.

    `field` is the field typed by it, or `None` for the base.
    """

    view: DefinitionName
    field: FieldName | None
    annotation: AnnotationText

    def describe(self) -> DiagnosticMessage:
        where = (
            self.view.root
            if self.field is None
            else f"{self.view.root}.{self.field.root}"
        )
        return DiagnosticMessage(
            f"{where}: cannot generate the type '{self.annotation.root}'."
        )


class UnsupportedMetadata(pydantic.BaseModel, Diagnostic, frozen=True):
    """A field's type, or a type argument of the base, is `Annotated` with
    metadata the generator cannot write out, e.g. `Field(pattern=...)`.

    `field` is the field typed by it, or `None` for the base.
    """

    view: DefinitionName
    field: FieldName | None
    metadata: AnnotationText

    def describe(self) -> DiagnosticMessage:
        where = (
            self.view.root
            if self.field is None
            else f"{self.view.root}.{self.field.root}"
        )
        return DiagnosticMessage(
            f"{where}: cannot write the metadata '{self.metadata.root}'. Name the "
            "annotated type with a `type` statement, e.g. "
            "`type Name = Annotated[...]`, and type the field with it."
        )


class Unimportable(pydantic.BaseModel, Diagnostic, frozen=True):
    """Generated from_model would import something it cannot import by its module and
    name, e.g. a class defined in a function: a field's type, the base, the from_model,
    or an Entity the View looks up or its ID type.

    `field` is the field typed by it, or `None` when no model field is: the base,
    the from_model, or what only a mapping function's parameters refer to.
    """

    view: DefinitionName
    field: FieldName | None
    annotation: AnnotationText

    def describe(self) -> DiagnosticMessage:
        where = (
            self.view.root
            if self.field is None
            else f"{self.view.root}.{self.field.root}"
        )
        return DiagnosticMessage(
            f"{where}: '{self.annotation.root}' cannot be imported by its "
            "module and name. Define it at module level."
        )


class NameClash(pydantic.BaseModel, Diagnostic, frozen=True):
    """Several things would be bound to one name in a generated module or function:
    two models, two functions, two parameters, or one of them and an import."""

    scope: Scope
    name: Identifier
    origins: tuple[AnnotationText, ...]

    def describe(self) -> DiagnosticMessage:
        origins = ", ".join(origin.root for origin in self.origins)
        return DiagnosticMessage(
            f"{self.scope.root}: the name '{self.name.root}' would refer to "
            f"each of {origins}."
        )


class ModelsAndMappingsInOneModule(pydantic.BaseModel, Diagnostic, frozen=True):
    """The layout generates View or WriteModel models and mapping functions into one
    module, so one file would overwrite the other."""

    module: ModulePath

    def describe(self) -> DiagnosticMessage:
        return DiagnosticMessage(
            f"{self.module.root}: models and mapping functions cannot be "
            "generated into the same module."
        )


type PlanDiagnostic = (
    GeneratedIntoDefiningModule
    | UnsupportedAnnotation
    | UnsupportedMetadata
    | Unimportable
    | NameClash
    | ModelsAndMappingsInOneModule
    | NoModuleFromLayout
)


class Inherited(pydantic.BaseModel, frozen=True):
    """A field the model's base declares with the same type, so the model does not
    declare it again."""


class ModelField(pydantic.BaseModel, frozen=True):
    """A field of a planned model: the Relation field it holds, and its type and
    default as source, or that the model inherits it from its base."""

    field: ir.RelationField
    type: TypeExpression | Inherited
    default: ValueExpression | ir.NoDefault


class OwnModel(pydantic.BaseModel, frozen=True):
    """A View's or WriteModel's own model, which no step created."""


class ModelPlan(pydantic.BaseModel, frozen=True):
    """One model to generate, and the models nested in it.

    `base` is the class it subclasses, as source. `uses` is every Symbol its class
    statement refers to: the base, the fields' types and the nested models.
    `step` is the step that created a nested model.
    """

    default_base: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("pydantic"), qualname=(Identifier("BaseModel"),)
    )

    view: DefinitionName
    symbol: Symbol
    base: TypeExpression
    fields: tuple[ModelField, ...]
    uses: frozenset[Symbol]
    nested: Mapping[FieldName, ModelPlan]
    step: ir.CreatingStep | OwnModel

    def role(self) -> AnnotationText:
        """What this model is, for a diagnostic: for a nested model, with where
        to rename it."""
        match self.view:
            case ViewName():
                definition = f"View {self.view.root}"
            case WriteModelName():
                definition = f"WriteModel {self.view.root}"
        match self.step:
            case OwnModel():
                return AnnotationText(f"the model of {definition}")
            case ir.CreatingStep() as step:
                return AnnotationText(
                    f"the model {step.root} nests in {definition}; set model_name= "
                    "on it"
                )

    def nested_in(self, field: ir.NestedField) -> ModelPlan:
        return self.nested[field.name]

    def requires(self) -> bool:
        """Whether building this model, or a model nested in it, reads a value the
        View requires."""
        return any(ModelPlan._required(field.field) for field in self.fields) or any(
            nested.requires() for nested in self.nested.values()
        )

    @staticmethod
    def _required(field: ir.RelationField) -> bool:
        match field:
            case ir.Field(value=value):
                pass
            case ir.NestedField(value=found):
                value = found
        match value:
            case ir.RequiredField() | ir.Lifted(field=ir.RequiredField()):
                return True
            case ir.CollectionLookup():
                return False
            case (
                ir.SubjectField()
                | ir.Added()
                | ir.Lifted()
                | ir.Lookup()
                | ir.ReverseLookup()
                | ir.ChainedLookup()
            ):
                return any(
                    ModelPlan.required_lookup(lookup) for lookup in value.lookups()
                )

    @staticmethod
    def required_lookup(lookup: ir.EntityLookup) -> bool:
        """Whether the View requires `lookup` to find an Entity, which it might
        not."""
        match lookup:
            case ir.Lookup(reference=reference):
                return isinstance(reference, ir.RequiredField)
            case ir.ReverseLookup(optionality=optionality):
                return optionality is Optionality.REQUIRED

    def with_nested(self) -> tuple[ModelPlan, ...]:
        """This model and every model nested in it, each after those it refers to."""
        return (
            *(
                model
                for nested in self.nested.values()
                for model in nested.with_nested()
            ),
            self,
        )


class UnionPlan(pydantic.BaseModel, frozen=True):
    """One Union model to generate: a `type` alias of the `Annotated` union of
    `variants`, the Variants' models, discriminated by `discriminator`."""

    annotated: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("typing"), qualname=(Identifier("Annotated"),)
    )
    discriminator_class: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("pydantic"), qualname=(Identifier("Discriminator"),)
    )

    union: UnionName
    symbol: Symbol
    discriminator: FieldName
    variants: tuple[Symbol, ...]

    @staticmethod
    def of(
        union: compiler.CompiledUnion | compiler.CompiledWriteModelUnion,
        layout: PythonLayout,
    ) -> Result[UnionPlan, DiagnosticsError[NoModuleFromLayout]]:
        """The model of a Union of Views or of WriteModels, where `layout` puts it,
        or why the layout gives it or a Variant's model no module."""
        placed = (layout.model_of(union), *map(layout.model_of, union.variants))
        symbols = [symbol for symbol in placed if isinstance(symbol, Symbol)]
        return DiagnosticsError.or_ok(
            (found for found in placed if isinstance(found, NoModuleFromLayout)),
            lambda: UnionPlan(
                union=union.name,
                symbol=symbols[0],
                discriminator=union.discriminator,
                variants=tuple(symbols[1:]),
            ),
        )

    def uses(self) -> frozenset[Symbol]:
        """Every Symbol the alias refers to."""
        return frozenset(
            {UnionPlan.annotated, UnionPlan.discriminator_class, *self.variants}
        )


class ParameterValues(enum.Enum):
    """What a lookup parameter maps each ID to."""

    ENTITY = "entity"
    """The one Entity holding the ID."""
    SORTED_SEQUENCE = "sorted sequence"
    """Every Entity holding the ID, in a SortedSequence ascending by `id`."""

    @staticmethod
    def of(lookup: ir.Finder) -> ParameterValues:
        """What the parameter of `lookup` maps each ID to."""
        match lookup:
            case ir.Lookup() | ir.ReverseLookup():
                return ParameterValues.ENTITY
            case ir.CollectionLookup():
                return ParameterValues.SORTED_SEQUENCE


class SortedSequenceAnnotation:
    """Writes `SortedSequence[<element>, Literal["id"]]`: a SortedSequence of
    `element`, ascending by the `id` of the Entity each is built from."""

    sequence: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath(SortedSequence.__module__),
        qualname=(Identifier(SortedSequence.__qualname__),),
    )
    literal: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("typing"), qualname=(Identifier("Literal"),)
    )
    symbols: typing.ClassVar[frozenset[Symbol]] = frozenset({sequence, literal})
    """Every Symbol the annotation refers to."""

    @staticmethod
    def of(
        element: TypeExpression, written: Callable[[Symbol], TypeExpression]
    ) -> TypeExpression:
        """The annotation of a SortedSequence of `element`, each Symbol in it
        as `written` writes it."""
        sequence = written(SortedSequenceAnnotation.sequence).root
        literal = written(SortedSequenceAnnotation.literal).root
        key = PythonString(EntityNode.primary_key.root).literal().root
        return TypeExpression(f"{sequence}[{element.root}, {literal}[{key}]]")


class LookupParameter(pydantic.BaseModel, frozen=True):
    """A mapping function's keyword parameter, mapping each value of the field
    `keyed_by` of the Entity `entity` to what holds it, as `values` says: its
    primary key for a resolved Reference, its one-to-one Reference for a reversed
    one, each to the Entity; its many-to-one Reference for a reversed one, to a
    SortedSequence of the Entities."""

    name: Identifier
    entity: type[pydantic.BaseModel]
    keyed_by: FieldName
    id_type: Symbol
    target: Symbol
    values: ParameterValues

    def value_annotation(self) -> TypeExpression:
        """The type each ID is mapped to, every module in it qualified."""
        target = self.target.qualified().root
        match self.values:
            case ParameterValues.ENTITY:
                return TypeExpression(target)
            case ParameterValues.SORTED_SEQUENCE:
                return SortedSequenceAnnotation.of(
                    TypeExpression(target), Symbol.qualified
                )

    def modules(self) -> frozenset[ModulePath]:
        """The modules `value_annotation` and the ID type refer to."""
        match self.values:
            case ParameterValues.ENTITY:
                annotation: frozenset[ModulePath] = frozenset()
            case ParameterValues.SORTED_SEQUENCE:
                annotation = frozenset(
                    symbol.module for symbol in SortedSequenceAnnotation.symbols
                )
        return annotation | {self.target.module, self.id_type.module}

    @staticmethod
    def name_for(entity: type[pydantic.BaseModel], keyed_by: FieldName) -> Identifier:
        """The parameter for `entity` by `keyed_by`, e.g. `department_by_id`, or
        `meta_campaign_by_channel_campaign_id`."""
        snake = PascalCase(entity.__name__).snake_case()
        return Identifier(f"{snake.root}_by_{keyed_by.root}")


class MappingFunctionPlan(pydantic.BaseModel, frozen=True):
    """What every mapping function to generate has: its Symbol, the from_model it
    maps, and its keyword parameters, an ID mapping per Entity and field it looks
    up."""

    symbol: Symbol
    from_model: Symbol
    lookups: tuple[LookupParameter, ...]

    def parameter_imports(self) -> frozenset[ModulePath]:
        """The modules the function's parameters refer to, each imported whole."""
        return frozenset(
            {
                self.from_model.module,
                *(
                    module
                    for parameter in self.lookups
                    for module in parameter.modules()
                ),
                *((FunctionPlan.mapping,) if self.lookups else ()),
            }
        )

    def scope(self) -> Scope:
        return Scope(self.symbol.describe().root)


class FunctionPlan(MappingFunctionPlan, frozen=True):
    """One mapping function to generate: from one instance of the View's from_model,
    and an ID mapping per Entity and field it looks up, to the View's model, or to
    `None` for a row the View's Filters exclude.

    `literals` has the Symbol of every class the Filters' literals are instances
    of, e.g. an enum or a RootModel.
    """

    source_parameter: typing.ClassVar[Identifier] = Identifier("source")
    required_helper: typing.ClassVar[Identifier] = Identifier("_required")
    """The function a mapping module defines when a View requires a value. It
    gives the value, or raises `ValueError` when it is `None`."""
    mapping: typing.ClassVar[ModulePath] = ModulePath("collections.abc")

    view: ViewName
    model: ModelPlan
    filters: tuple[ir.Filter, ...]
    literals: Mapping[type, Symbol]

    @staticmethod
    def of(
        view: compiler.CompiledView, model: ModelPlan, module: ModulePath
    ) -> Result[FunctionPlan, DiagnosticsError[PlanDiagnostic]]:
        """The View's mapping function, generated into `module`, building `model`."""
        lookups = view.relation.lookups()
        used = _DefinitionsUsed(view.name, module)
        symbols: dict[type, Symbol] = {}
        diagnostics: list[PlanDiagnostic] = []
        literal_types = tuple(
            dict.fromkeys(
                literal_type
                for kept in view.relation.filters
                for literal_type in FunctionPlan._literal_types(kept)
            )
        )
        for named in (
            view.from_model,
            *(t for lookup in lookups for t in (lookup.target, lookup.id_type)),
            *literal_types,
        ):
            used.use(named)
            match Symbol.of(named):
                case Ok(symbol):
                    symbols[named] = symbol
                case Err():
                    diagnostics.append(
                        Unimportable(
                            view=view.name,
                            field=None,
                            annotation=AnnotationText.of(named),
                        )
                    )
        diagnostics.extend(used.diagnostics())
        return DiagnosticsError.or_ok(
            diagnostics,
            lambda: FunctionPlan(
                view=view.name,
                symbol=Symbol(
                    module=module, qualname=(Identifier(view.names.function.root),)
                ),
                from_model=symbols[view.from_model],
                model=model,
                lookups=tuple(
                    LookupParameter(
                        name=LookupParameter.name_for(lookup.target, lookup.keyed_by()),
                        entity=lookup.target,
                        keyed_by=lookup.keyed_by(),
                        target=symbols[lookup.target],
                        id_type=symbols[lookup.id_type],
                        values=ParameterValues.of(lookup),
                    )
                    for lookup in lookups
                ),
                filters=view.relation.filters,
                literals={
                    literal_type: symbols[literal_type]
                    for literal_type in literal_types
                },
            ),
        )

    @staticmethod
    def _literal_types(kept: ir.Filter) -> tuple[type, ...]:
        """The class of every enum member and RootModel among `kept`'s literals."""
        match kept:
            case ir.FilterComparison(operand=operand):
                return FunctionPlan._classes_of(operand)
            case ir.FilterIsNull():
                return ()
            case ir.FilterAnd(terms=terms) | ir.FilterOr(terms=terms):
                return tuple(
                    literal_type
                    for term in terms
                    for literal_type in FunctionPlan._literal_types(term)
                )
            case ir.FilterNot(term=term):
                return FunctionPlan._literal_types(term)

    @staticmethod
    def _classes_of(operand: ir.SubjectField | ir.FilterLiteral) -> tuple[type, ...]:
        match operand:
            case ir.SubjectField() | ir.ScalarLiteral():
                return ()
            case ir.EnumLiteral(member=member):
                return (type(member),)
            case ir.RootModelLiteral(instance=instance, root=root):
                return (type(instance), *FunctionPlan._classes_of(root))

    def literal_symbol(self, literal_type: type) -> Symbol:
        """The Symbol of a class one of the Filters' literals is an instance of.

        The plan has one for every such class.
        """
        return self.literals[literal_type]

    def parameter_of(self, lookup: ir.Finder) -> LookupParameter:
        """The parameter holding the Entities `lookup` finds.

        The plan has a parameter for every lookup of the View's Relation.
        """
        (found,) = (
            parameter
            for parameter in self.lookups
            if parameter.entity is lookup.target
            and parameter.keyed_by == lookup.keyed_by()
        )
        return found

    def imports(self) -> frozenset[ModulePath]:
        """The modules the function refers to, each imported whole."""
        return self.parameter_imports() | {
            self.model.symbol.module,
            *(symbol.module for symbol in self.literals.values()),
        }


class VariantCall(pydantic.BaseModel, frozen=True):
    """A call of a Variant's mapping function from a Union's: `function`, passed
    the from_model and each of `lookups`, its keyword parameters, by name."""

    function: Symbol
    lookups: tuple[Identifier, ...]


class UnionFunctionPlan(MappingFunctionPlan, frozen=True):
    """One Union's mapping function to generate: from one instance of the from_model
    its Variants read, and the lookup parameters of every Variant's mapping
    function, to the model of the first Variant whose function maps it, or to
    `None` when none does.

    `lookups` has each parameter of a Variant's function once.
    """

    found: typing.ClassVar[Identifier] = Identifier("found")
    """The variable holding what the Variants' functions have mapped so far."""

    union: UnionName
    model: Symbol
    variants: tuple[VariantCall, ...]

    @staticmethod
    def of(
        union: compiler.CompiledUnion,
        model: Symbol,
        module: ModulePath,
        variants: Sequence[FunctionPlan | UnionFunctionPlan],
    ) -> UnionFunctionPlan:
        """The Union's mapping function, generated into `module`, building `model`
        by calling `variants`, the Variants' mapping functions, in turn."""
        return UnionFunctionPlan(
            union=union.name,
            symbol=Symbol(
                module=module, qualname=(Identifier(union.names.function.root),)
            ),
            from_model=variants[0].from_model,
            model=model,
            lookups=tuple(
                dict.fromkeys(
                    parameter for variant in variants for parameter in variant.lookups
                )
            ),
            variants=tuple(
                VariantCall(
                    function=variant.symbol,
                    lookups=tuple(parameter.name for parameter in variant.lookups),
                )
                for variant in variants
            ),
        )

    def called(self, call: VariantCall) -> Symbol | Identifier:
        """How the function refers to a Variant's: by name in its own module, else
        by its Symbol, its module imported whole."""
        if call.function.module == self.symbol.module:
            return call.function.bound_name()
        return call.function

    def imports(self) -> frozenset[ModulePath]:
        """The modules the function refers to, each imported whole."""
        return self.parameter_imports() | {
            self.model.module,
            *(
                called.module
                for call in self.variants
                if isinstance(called := self.called(call), Symbol)
            ),
        }


class UnwritableError(Exception):
    """An object generated source cannot write as an expression, e.g. a `dict`."""

    def __init__(self, value: MetadataValue) -> None:
        self.value = value
        super().__init__(f"{value!r} cannot be written as an expression")


class _AnnotationRenderer:
    """Writes one field's annotation and default as source, collecting what they
    refer to.

    Problems are collected rather than returned early, so every unsupported part
    of an annotation is reported.
    """

    literal: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("typing"), qualname=(Identifier("Literal"),)
    )
    missing: typing.ClassVar[Symbol] = Symbol(
        module=ModulePath("pydantic"), qualname=(Identifier("MISSING"),)
    )

    def __init__(
        self,
        view: DefinitionName,
        field: FieldName | None,
        one_to_one_marker: OneToOneMarker,
    ) -> None:
        self.view = view
        self.field = field
        self.one_to_one_marker = one_to_one_marker
        self.symbols: set[Symbol] = set()
        self.diagnostics: list[PlanDiagnostic] = []

    def render_base(self, base: type[pydantic.BaseModel]) -> TypeExpression:
        """`base` as source: `pydantic.BaseModel` as imported from `pydantic`, a
        parameterised generic model as its generic class and type arguments."""
        if base is pydantic.BaseModel:
            self.symbols.add(ModelPlan.default_base)
            return ModelPlan.default_base.reference()
        generic = base.__pydantic_generic_metadata__
        origin = generic["origin"]
        if origin is None:
            return self._named(base)
        arguments = ", ".join(self.render(arg).root for arg in generic["args"])
        return TypeExpression(f"{self._named(origin).root}[{arguments}]")

    def render(self, annotation: ir.RuntimeAnnotation) -> TypeExpression:
        origin = typing.get_origin(annotation)
        if origin is None:
            return self._unparameterised(annotation)
        return self._parameterised(annotation, origin, typing.get_args(annotation))

    def _unparameterised(self, annotation: ir.RuntimeAnnotation) -> TypeExpression:
        if annotation is None or annotation is types.NoneType:
            return TypeExpression("None")
        if annotation is Ellipsis:
            return TypeExpression("...")
        if annotation is pydantic.MISSING:
            self.symbols.add(_AnnotationRenderer.missing)
            return _AnnotationRenderer.missing.reference()
        if isinstance(annotation, (type, typing.TypeAliasType)):
            return self._named(annotation)
        return self._unsupported(annotation)

    def render_default(
        self, default: ir.DefaultValue | ir.NoDefault
    ) -> ValueExpression | ir.NoDefault:
        match default:
            case ir.NoDefault():
                return default
            case ir.ScalarDefault(root=value):
                return ValueExpression.of_scalar(value)
            case ir.MissingDefault():
                self.symbols.add(_AnnotationRenderer.missing)
                written = _AnnotationRenderer.missing.reference().root
            case ir.EmptyListDefault():
                written = "[]"
            case ir.EmptyDictDefault():
                written = "{}"
            case ir.EnumDefault(member=member):
                return ValueExpression.of_enum_member(self._named(type(member)), member)
        return ValueExpression(written)

    def _parameterised(
        self,
        annotation: ir.RuntimeAnnotation,
        origin: ir.RuntimeAnnotation,
        args: Sequence[ir.RuntimeAnnotation],
    ) -> TypeExpression:
        if origin is typing.Union:
            # `None` last, so a field widened with `MISSING` reads `X | MISSING | None`.
            ordered = sorted(args, key=lambda arg: arg is types.NoneType)
            return TypeExpression(" | ".join(self.render(arg).root for arg in ordered))
        if origin is typing.Literal and all(
            _AnnotationRenderer._writable_in_literal(arg) for arg in args
        ):
            self.symbols.add(_AnnotationRenderer.literal)
            values: list[str] = []
            for arg in args:
                match self._value(arg):
                    case Ok(value):
                        values.append(value.root)
                    case Err():
                        return self._unsupported(annotation)
            return TypeExpression(
                f"{_AnnotationRenderer.literal.reference().root}[{', '.join(values)}]"
            )
        if origin is typing.Annotated:
            return self.render_annotated(args[0], args[1:])
        if origin is typing.Literal or not args:
            return self._unsupported(annotation)
        rendered = ", ".join(self.render(arg).root for arg in args)
        return TypeExpression(f"{self.render(origin).root}[{rendered}]")

    @staticmethod
    def _writable_in_literal(arg: ir.RuntimeAnnotation) -> bool:
        """Whether `arg` can be written in a `Literal`: a string, an integer, a
        boolean, `None`, or an enum member named by an identifier, as a narrowing
        Filter gives."""
        match arg:
            case enum.Enum():
                return narrowing.nameable(arg)
            case None:
                return True
            case _:
                return type(arg) in (str, int, bool)

    def render_annotated(
        self,
        annotated: ir.RuntimeAnnotation,
        metadata: Sequence[AnnotationMetadata],
    ) -> TypeExpression:
        """`Annotated[<annotated>, <metadata>...]`, so the generated model
        validates as the annotated type does. A field's type is rendered with the
        metadata pydantic moved from it to the field, e.g. of `PastAwareDatetime`.

        A generated model is not an Entity, so it leaves the one-to-one marker out,
        as it does when the marker marks the whole field. Metadata the generator
        cannot write is reported, as is any problem with the annotated type.
        """
        rendered = self.render(annotated)
        kept = [item for item in metadata if not self.one_to_one_marker.marks(item)]
        if not kept:
            return rendered
        written: list[str] = []
        for item in kept:
            match self._value(item):
                case Ok(value):
                    written.append(value.root)
                case Err(error):
                    self.diagnostics.append(
                        UnsupportedMetadata(
                            view=self.view,
                            field=self.field,
                            metadata=AnnotationText(repr(error.value)),
                        )
                    )
        self.symbols.add(UnionPlan.annotated)
        arguments = ", ".join([rendered.root, *written])
        return TypeExpression(f"{UnionPlan.annotated.reference().root}[{arguments}]")

    def _value(self, value: MetadataValue) -> Result[ValueExpression, UnwritableError]:
        """`value` as an expression: a string, bytes, a finite number, a boolean
        or `None`, as ruff formats it; an enum member named by an identifier; a class, function or `type`
        alias, by name; or a dataclass instance as a call of its class."""
        match value:
            case enum.Enum() if narrowing.nameable(value):
                return Ok(
                    ValueExpression.of_enum_member(self._named(type(value)), value)
                )
            case type() | typing.TypeAliasType() | types.FunctionType():
                return Ok(ValueExpression(self._named(value).root))
            case _ if dataclasses.is_dataclass(value) and not isinstance(value, type):
                return self._dataclass_call(value)
            case _ if (
                value is None
                or type(value) in (str, bytes, bool, int)
                or (type(value) is float and math.isfinite(value))
            ):
                return Ok(ValueExpression.of_scalar(value))
            case _:
                return Err(UnwritableError(value))

    def _dataclass_call(
        self, instance: DataclassInstance
    ) -> Result[ValueExpression, UnwritableError]:
        """`instance` as a call of its class with the fields its constructor takes,
        but for those at their default. That fails when a field cannot be written,
        or the call would not give an equal instance."""
        fields = {
            field.name: getattr(instance, field.name)
            for field in dataclasses.fields(instance)
            if field.init and getattr(instance, field.name) != field.default
        }
        arguments: list[str] = []
        for name, field in fields.items():
            match self._value(field):
                case Ok(written):
                    arguments.append(f"{name}={written.root}")
                case Err():
                    return Err(UnwritableError(instance))
        try:
            rebuilt = type(instance)(**fields)
        except TypeError, ValueError:
            return Err(UnwritableError(instance))
        if rebuilt != instance:
            return Err(UnwritableError(instance))
        called = self._named(type(instance)).root
        return Ok(ValueExpression(f"{called}({', '.join(arguments)})"))

    def _named(self, annotation: ir.RuntimeAnnotation) -> TypeExpression:
        match Symbol.of(annotation):
            case Ok(symbol):
                self.symbols.add(symbol)
                return symbol.reference()
            case Err():
                self.diagnostics.append(
                    Unimportable(
                        view=self.view,
                        field=self.field,
                        annotation=AnnotationText.of(annotation),
                    )
                )
                return TypeExpression(repr(annotation))

    def _unsupported(self, annotation: ir.RuntimeAnnotation) -> TypeExpression:
        self.diagnostics.append(
            UnsupportedAnnotation(
                view=self.view,
                field=self.field,
                annotation=AnnotationText.of(annotation),
            )
        )
        return TypeExpression(repr(annotation))


class _PlannedModel(pydantic.BaseModel, frozen=True):
    """A View's or WriteModel's model, planned even when that found problems."""

    plan: ModelPlan
    diagnostics: tuple[PlanDiagnostic, ...]


class _ModelPlanner:
    """Plans the model of one View or WriteModel, and one per nested resolved field."""

    def __init__(
        self,
        view: DefinitionName,
        module: ModulePath,
        one_to_one_marker: OneToOneMarker,
    ) -> None:
        self.view = view
        self.module = module
        self.one_to_one_marker = one_to_one_marker
        self.diagnostics: list[PlanDiagnostic] = []
        self.used = _DefinitionsUsed(view, module)

    @staticmethod
    def definition_model(
        compiled: compiler.CompiledView | compiler.CompiledWriteModel,
        module: ModulePath,
        one_to_one_marker: OneToOneMarker,
    ) -> _PlannedModel:
        planner = _ModelPlanner(compiled.name, module, one_to_one_marker)
        planner.used.use(compiled.from_model)
        match compiled:
            case compiler.CompiledView(names=names):
                plan = planner.plan(
                    names.model, compiled.relation, compiled.base, OwnModel(), ()
                )
            case compiler.CompiledWriteModel(names=names):
                plan = planner.plan(
                    names, compiled.relation, compiled.base, OwnModel(), ()
                )
        return _PlannedModel(
            plan=plan,
            diagnostics=(*planner.diagnostics, *planner.used.diagnostics()),
        )

    def plan(
        self,
        names: ModelNames,
        relation: ir.Relation,
        base: type[pydantic.BaseModel],
        step: ir.CreatingStep | OwnModel,
        enclosing: tuple[Identifier, ...],
    ) -> ModelPlan:
        """The model of `relation`, subclassing `base`, created by `step`, as a
        class nested in the class `enclosing` names, or at the top of the module.

        A nested model is a class nested in its parent's, so its name need only
        differ from its siblings' and from the names its parent's fields use.

        The compiler has checked that each kept field `base` declares has the type
        it declares, so the model inherits it, unless a step gave it a default,
        which only a declaration can set. Nested models subclass the default base.
        """
        fields: list[ModelField] = []
        uses: set[Symbol] = set()
        base_renderer = _AnnotationRenderer(self.view, None, self.one_to_one_marker)
        rendered_base = base_renderer.render_base(base)
        self._record(base_renderer, uses)
        nested: dict[FieldName, ModelPlan] = {}
        qualname = (*enclosing, names.name.identifier())
        for field in relation.fields:
            renderer = _AnnotationRenderer(
                self.view, field.name, self.one_to_one_marker
            )
            match field:
                case _ if (
                    field.name.root in base.model_fields
                    and field.default == ir.NoDefault()
                ):
                    rendered = Inherited()
                case ir.Field():
                    rendered = renderer.render_annotated(
                        field.annotation(), field.info.metadata
                    )
                case ir.NestedField(value=found, relation=nested_relation):
                    self.used.use(found.entity())
                    model = self.plan(
                        names.nested_in(field),
                        nested_relation,
                        pydantic.BaseModel,
                        field.step,
                        qualname,
                    )
                    nested[field.name] = model
                    uses.add(model.symbol)
                    # The class body defines it, so refers to it by its own name.
                    local = TypeExpression(model.symbol.qualname[-1].root)
                    match found:
                        case ir.CollectionLookup():
                            uses |= SortedSequenceAnnotation.symbols
                            rendered = SortedSequenceAnnotation.of(
                                local, Symbol.reference
                            )
                        case ir.Lookup() | ir.ReverseLookup() | ir.ChainedLookup():
                            rendered = field.optionality().annotate_text(local)
            fields.append(
                ModelField(
                    field=field,
                    type=rendered,
                    default=renderer.render_default(field.default),
                )
            )
            self._record(renderer, uses)
        return ModelPlan(
            view=self.view,
            symbol=Symbol(module=self.module, qualname=qualname),
            base=rendered_base,
            fields=tuple(fields),
            uses=frozenset(uses),
            nested=nested,
            step=step,
        )

    def _record(self, renderer: _AnnotationRenderer, uses: set[Symbol]) -> None:
        """Adds what `renderer` referred to to `uses`, and keeps its diagnostics."""
        uses |= renderer.symbols
        for symbol in renderer.symbols:
            self.used.use_symbol(symbol)
        self.diagnostics.extend(renderer.diagnostics)


class _PlannedUnions(pydantic.BaseModel, frozen=True):
    """Every Union's model, and each Union of Views' mapping function, by
    module."""

    models: Mapping[ModulePath, tuple[UnionPlan, ...]]
    functions: Mapping[ModulePath, tuple[UnionFunctionPlan, ...]]
    diagnostics: tuple[PlanDiagnostic, ...]

    @staticmethod
    def of(
        unions: Iterable[compiler.CompiledUnion],
        write_model_unions: Iterable[compiler.CompiledWriteModelUnion],
        layout: PythonLayout,
        mapped: Mapping[ViewName | UnionName, FunctionPlan | UnionFunctionPlan],
    ) -> _PlannedUnions:
        """`unions` and `write_model_unions` have each Union after those nested in
        it, and `mapped` the planned mapping function of each View.

        A Union gets no mapping function when a Variant's could not be planned,
        which is reported already. A Union of WriteModels gets none at all. A Union
        the layout gives no module is reported, and gets neither.
        """
        functions_of = dict(mapped)
        models: dict[ModulePath, list[UnionPlan]] = {}
        functions: dict[ModulePath, list[UnionFunctionPlan]] = {}
        reported: list[PlanDiagnostic] = []
        for union in unions:
            match UnionPlan.of(union, layout):
                case Ok(planned):
                    pass
                case Err(error):
                    reported.extend(error.diagnostics)
                    continue
            symbol = planned.symbol
            models.setdefault(symbol.module, []).append(planned)
            variants = tuple(
                functions_of[variant.name]
                for variant in union.variants
                if variant.name in functions_of
            )
            match layout.mappings:
                case WithoutMappings():
                    continue
                case mappings if len(variants) == len(union.variants):
                    pass
                case _:
                    continue
            match NoModuleFromLayout.check(mappings, LayoutRole.MAPPINGS, union):
                case NoModuleFromLayout() as unplaced:
                    reported.append(unplaced)
                case module:
                    function = UnionFunctionPlan.of(union, symbol, module, variants)
                    functions.setdefault(function.symbol.module, []).append(function)
                    functions_of[union.name] = function
        for write_model_union in write_model_unions:
            match UnionPlan.of(write_model_union, layout):
                case Ok(planned):
                    models.setdefault(planned.symbol.module, []).append(planned)
                case Err(error):
                    reported.extend(error.diagnostics)
        return _PlannedUnions(
            models={module: tuple(planned) for module, planned in models.items()},
            functions={module: tuple(planned) for module, planned in functions.items()},
            diagnostics=tuple(reported),
        )


class PythonPlan(pydantic.BaseModel, frozen=True):
    """Every model and mapping function to generate, by module: View models in
    View order, then WriteModel models in WriteModel order, then the models of Unions of
    Views, then of Unions of WriteModels, each Union after the Unions nested in it.

    `models` holds each View's and WriteModel's own model; its nested models are in
    it. `unions` holds each Union's model, and `union_functions` each Union of
    Views' mapping function. `requiring` are the modules of mapping functions that read
    a value a View requires, so they define `FunctionPlan.required_helper`.
    """

    models: Mapping[ModulePath, tuple[ModelPlan, ...]]
    unions: Mapping[ModulePath, tuple[UnionPlan, ...]]
    functions: Mapping[ModulePath, tuple[FunctionPlan, ...]]
    union_functions: Mapping[ModulePath, tuple[UnionFunctionPlan, ...]]
    requiring: frozenset[ModulePath]

    def model_modules(self) -> tuple[ModulePath, ...]:
        """Every module models go to, in module order."""
        return ModulePath.ordered(self.models.keys() | self.unions.keys())

    def function_modules(self) -> tuple[ModulePath, ...]:
        """Every module mapping functions go to, in module order."""
        return ModulePath.ordered(self.functions.keys() | self.union_functions.keys())

    @staticmethod
    def of(
        compiled: compiler.CompiledCatalog, layout: PythonLayout
    ) -> Result[PythonPlan, DiagnosticsError[PlanDiagnostic]]:
        """The plan, or every diagnostic. Each diagnostic is reported once, even
        when both a model and a mapping function run into it. A type a model field
        cannot import is reported for that field only, not again for the mapping
        function that looks it up. Models leave the catalog's one-to-one markers out.

        A View, WriteModel or Union the layout gives no `ModulePath` is reported, and
        not planned."""
        diagnostics: dict[PlanDiagnostic, None] = {}
        models: dict[ModulePath, list[ModelPlan]] = {}
        functions: dict[ModulePath, list[FunctionPlan]] = {}
        mapped: dict[ViewName | UnionName, FunctionPlan | UnionFunctionPlan] = {}
        for view in compiled.views:
            match NoModuleFromLayout.check(layout.models, LayoutRole.MODELS, view):
                case NoModuleFromLayout() as unplaced:
                    diagnostics[unplaced] = None
                    continue
                case module:
                    pass
            model = _ModelPlanner.definition_model(
                view, module, compiled.one_to_one_marker
            )
            diagnostics.update(dict.fromkeys(model.diagnostics))
            models.setdefault(model.plan.symbol.module, []).append(model.plan)
            match layout.mappings:
                case WithoutMappings():
                    continue
                case mappings:
                    pass
            match NoModuleFromLayout.check(mappings, LayoutRole.MAPPINGS, view):
                case NoModuleFromLayout() as unplaced:
                    diagnostics[unplaced] = None
                    continue
                case module:
                    pass
            match FunctionPlan.of(view, model.plan, module):
                case Ok(function):
                    functions.setdefault(function.symbol.module, []).append(function)
                    mapped[view.name] = function
                case Err(error):
                    unimportable_fields = {
                        diagnostic.annotation
                        for diagnostic in model.diagnostics
                        if isinstance(diagnostic, Unimportable)
                    }
                    diagnostics.update(
                        dict.fromkeys(
                            diagnostic
                            for diagnostic in error.diagnostics
                            if not isinstance(diagnostic, Unimportable)
                            or diagnostic.annotation not in unimportable_fields
                        )
                    )
        for write_model in compiled.write_models:
            match NoModuleFromLayout.check(
                layout.models, LayoutRole.MODELS, write_model
            ):
                case NoModuleFromLayout() as unplaced:
                    diagnostics[unplaced] = None
                    continue
                case module:
                    pass
            model = _ModelPlanner.definition_model(
                write_model, module, compiled.one_to_one_marker
            )
            diagnostics.update(dict.fromkeys(model.diagnostics))
            models.setdefault(model.plan.symbol.module, []).append(model.plan)
        unions = _PlannedUnions.of(
            compiled.unions, compiled.write_model_unions, layout, mapped
        )
        diagnostics.update(dict.fromkeys(unions.diagnostics))
        plan = PythonPlan(
            models={module: tuple(planned) for module, planned in models.items()},
            unions=unions.models,
            functions={module: tuple(planned) for module, planned in functions.items()},
            union_functions=unions.functions,
            requiring=frozenset(
                module
                for module, planned in functions.items()
                if any(function.model.requires() for function in planned)
            ),
        )
        diagnostics.update(dict.fromkeys(plan._layout_diagnostics()))
        return DiagnosticsError.or_ok(diagnostics, lambda: plan)

    def _layout_diagnostics(self) -> Iterable[PlanDiagnostic]:
        for module in self.model_modules():
            yield from self._model_clashes(module)
        for module in self.function_modules():
            yield from self._function_clashes(module)
        yield from (
            ModelsAndMappingsInOneModule(module=module)
            for module in ModulePath.ordered(
                set(self.model_modules()) & set(self.function_modules())
            )
        )

    def _model_clashes(self, module: ModulePath) -> Iterable[NameClash]:
        """The names the models of `module` and their imports bind twice."""
        namespace = Namespace(Scope(module.root))
        defined: list[tuple[Symbol, AnnotationText, Iterable[Symbol]]] = [
            (
                union.symbol,
                AnnotationText(f"the model of Union {union.union.root}"),
                union.uses(),
            )
            for union in self.unions.get(module, ())
        ]
        defined.extend(
            (model.symbol, model.role(), model.uses)
            for model in self.models.get(module, ())
        )
        for symbol, role, _ in defined:
            namespace.define(
                symbol.bound_name(),
                AnnotationText(f"{symbol.describe().root} ({role.root})"),
            )
        nested = tuple(
            model for own in self.models.get(module, ()) for model in own.with_nested()
        )
        for used in (
            *(used for _, _, uses in defined for used in uses),
            *(used for model in nested for used in model.uses),
        ):
            if used.module != module:
                namespace.refer(used.bound_name(), used.imported().describe())
        yield from namespace.clashes()
        for model in nested:
            yield from Namespace.of_class(model).clashes()

    def _function_clashes(self, module: ModulePath) -> Iterable[NameClash]:
        """The names the mapping functions of `module`, their imports and the
        scopes of each bind twice."""
        functions = self.functions.get(module, ())
        union_functions = self.union_functions.get(module, ())
        namespace = Namespace(Scope(module.root))
        for function in (*union_functions, *functions):
            match function:
                case FunctionPlan(view=name):
                    role = f"the mapping function of View {name.root}"
                case UnionFunctionPlan(union=name):
                    role = f"the mapping function of Union {name.root}"
            namespace.define(
                function.symbol.bound_name(),
                AnnotationText(f"{function.symbol.describe().root} ({role})"),
            )
            for imported in function.imports():
                namespace.refer_to_module(imported)
        if module in self.requiring:
            namespace.define(
                FunctionPlan.required_helper,
                AnnotationText(
                    f"{module.root}.{FunctionPlan.required_helper.root} (the "
                    "function giving each value a View requires)"
                ),
            )
        yield from namespace.clashes()
        for function in functions:
            yield from Namespace.of_function(function).clashes()
        for union_function in union_functions:
            yield from Namespace.of_union_function(union_function).clashes()


class Namespace:
    """The names generated source binds in one Scope, with what each refers to."""

    def __init__(self, scope: Scope) -> None:
        self.scope = scope
        self.bound: dict[Identifier, list[AnnotationText]] = {}

    def define(self, name: Identifier, origin: AnnotationText) -> None:
        """Binds `name` to a thing generated here. Each binding counts, so two
        Views generating one name clash."""
        self.bound.setdefault(name, []).append(origin)

    def refer(self, name: Identifier, origin: AnnotationText) -> None:
        """Refers to `name`, imported or built in. Referring to the same thing
        twice is one binding."""
        origins = self.bound.setdefault(name, [])
        if origin not in origins:
            origins.append(origin)

    def refer_to_module(self, module: ModulePath) -> None:
        """Refers to `module` by its full path, so to its top-level package."""
        top_level = module.top_level()
        self.refer(top_level, AnnotationText(f"the module {top_level.root}"))

    @staticmethod
    def of_class(model: ModelPlan) -> Namespace:
        """A model's class body: the models nested in it, and the names its
        fields' types refer to, which those would shadow."""
        namespace = Namespace(Scope(model.symbol.describe().root))
        children = {child.symbol for child in model.nested.values()}
        for child in model.nested.values():
            namespace.define(
                child.symbol.qualname[-1],
                AnnotationText(f"{child.symbol.describe().root} ({child.role().root})"),
            )
        names = {child.symbol.qualname[-1] for child in model.nested.values()}
        for field in model.fields:
            # A field binds its name in the class body only by its default, but
            # pydantic reads a class of the field's name as its default too.
            if Identifier(field.field.name.root) in names:
                namespace.define(
                    Identifier(field.field.name.root),
                    AnnotationText(
                        f"the field {model.symbol.describe().root}."
                        f"{field.field.name.root}"
                    ),
                )
        # Each nested class subclasses the default base, by its name in this body.
        bases = {ModelPlan.default_base} if children else set[Symbol]()
        for used in (model.uses - children) | bases:
            namespace.refer(used.bound_name(), used.imported().describe())
        return namespace

    @staticmethod
    def of_function(function: FunctionPlan) -> Namespace:
        """A function's parameters, and the module its body builds models from."""
        namespace = Namespace(function.scope())
        namespace.define(
            FunctionPlan.source_parameter,
            AnnotationText(
                f"the parameter for the from_model {function.from_model.describe().root}"
            ),
        )
        for parameter in function.lookups:
            namespace.define(
                parameter.name,
                AnnotationText(f"the parameter for {parameter.target.describe().root}"),
            )
        namespace.refer_to_module(function.model.symbol.module)
        return namespace

    @staticmethod
    def of_union_function(function: UnionFunctionPlan) -> Namespace:
        """A Union function's parameters and variable, the functions it calls by
        name, and the modules it refers to."""
        namespace = Namespace(function.scope())
        namespace.define(
            FunctionPlan.source_parameter,
            AnnotationText(
                f"the parameter for the from_model {function.from_model.describe().root}"
            ),
        )
        for parameter in function.lookups:
            namespace.define(
                parameter.name,
                AnnotationText(f"the parameter for {parameter.target.describe().root}"),
            )
        namespace.define(
            UnionFunctionPlan.found,
            AnnotationText("the variable holding the mapped Variant"),
        )
        for call in function.variants:
            match function.called(call):
                case Identifier() as name:
                    namespace.refer(name, call.function.describe())
                case Symbol() as symbol:
                    namespace.refer_to_module(symbol.module)
        namespace.refer_to_module(function.model.module)
        return namespace

    def clashes(self) -> Iterable[NameClash]:
        for name, origins in self.bound.items():
            if len(origins) > 1:
                yield NameClash(
                    scope=self.scope,
                    name=name,
                    origins=tuple(sorted(origins, key=lambda text: text.root)),
                )
